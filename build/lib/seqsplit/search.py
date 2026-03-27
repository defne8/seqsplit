"""
Beam search for optimal overhang selection.

Two scoring modes
-----------------
greedy (rollout_samples=0)
    Each candidate prefix is scored by the fidelity of just the overhangs
    chosen so far. No lookahead component. Fast and recommended.

rollout (rollout_samples>0)
    Each candidate prefix is extended to complete paths by sampling the
    remaining overhang positions uniformly at random, *rollout_samples* times.
    The heuristic score used to guide the search is a percentile of those
    complete-path fidelities (``heuristic_percentile=100`` → maximum, the
    default). A lower percentile creates a more pessimistic heuristic.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .tables import LigationTable


def compute_log_fidelities(
    all_oh_sets: np.ndarray,
    table: LigationTable,
) -> np.ndarray:
    """
    Compute per-path log fidelity for a batch of complete overhang sets.

    Parameters
    ----------
    all_oh_sets : np.ndarray, shape (batch, n_overhangs), dtype int32
        Row indices into the ligation table for each selected overhang.
    table : LigationTable

    Returns
    -------
    np.ndarray, shape (batch,), dtype float32
        Log fidelity per path.
    """
    all_oh_sets = all_oh_sets.astype(np.int32)
    lig = table.lig_freqs_mtrx          # (N, N) uint16
    rcm  = table.rev_comp_row_idx_map   # (N,) int32
    rcol = table.row_col_idx_map        # (N,) int32

    rc_sets     = rcm[all_oh_sets]       # (batch, n)  row idx of RC
    oh_col_sets = rcol[all_oh_sets]      # (batch, n)  col idx of oh
    rc_col_sets = rcol[rc_sets]          # (batch, n)  col idx of RC

    # Columns present in the reaction: both each overhang and its RC
    all_col_idx = np.concatenate([oh_col_sets, rc_col_sets], axis=1)  # (batch, 2n)

    # Correct ligation counts (fidelity numerators)
    correct = (
        lig[all_oh_sets, rc_col_sets] +
        lig[rc_sets,     oh_col_sets]
    ).astype(np.float32)                 # (batch, n)

    # Total junction ligation event counts (fidelity denominators)
    oh_totals = lig[all_oh_sets[:, :, None], all_col_idx[:, None, :]].sum(axis=2)
    rc_totals = lig[rc_sets[:, :, None],     all_col_idx[:, None, :]].sum(axis=2)
    total = (oh_totals + rc_totals).astype(np.float32)  # (batch, n)

    # Sum of log terms across overhangs (this is the overall log fidelity)
    return np.log(correct / total).sum(axis=1)


def batch_rollout_score(
    possible_idx_matrix: np.ndarray,
    prefix_matrix: np.ndarray,
    total_num_regions: int,
    beam_width: int,
    rollout_samples: int,
    rng: np.random.Generator,
    table: LigationTable,
    heuristic_percentile: float = 100.0,
) -> np.ndarray:
    """
    Score each candidate prefix using random rollouts of the remaining overhang positions.

    Parameters
    ----------
    possible_idx_matrix : np.ndarray, shape (total_num_regions, branching_factor)
    prefix_matrix : np.ndarray, shape (beam_width × branching_factor, depth)
        All candidate prefixes for the current expansion step.
    total_num_regions : int
    beam_width : int
    rollout_samples : int
        Number of random completions per candidate.
        If 0, scores the prefix as-is (greedy search mode).
    rng : np.random.Generator
    table : LigationTable
    heuristic_percentile : float
        100 → use the max rollout score (default).
        Lower percentile values are more pessimistic.

    Returns
    -------
    np.ndarray, shape (beam_width × branching_factor, 1)
        Heuristic score for each candidate.
    """
    beam_width_x_bf, num_constr_ohs = prefix_matrix.shape
    branching_factor = beam_width_x_bf // beam_width
    num_rand_ohs = total_num_regions - num_constr_ohs

    # ----- Greedy mode or complete path: score prefix directly -----
    if rollout_samples == 0 or num_rand_ohs == 0:
        scores = compute_log_fidelities(prefix_matrix.astype(np.int32), table)
        return scores[:, None]

    # ----- Rollout mode -----
    # Sample uniformly from the branching_factor candidates at each remaining region
    rand_pos = rng.integers(
        0, branching_factor, size=(rollout_samples, num_rand_ohs)
    ).astype(np.uint8)  # (rollout_samples, num_rand_ohs)

    # Convert random positions integers to ligation-table row indices
    rollout_oh_idx = possible_idx_matrix[-num_rand_ohs:, :][
        np.arange(num_rand_ohs), rand_pos
    ].astype(np.int32)  # (rollout_samples, num_rand_ohs)

    # Tile prefix and rollout completions to form full paths
    rep_prefix = np.repeat(prefix_matrix, rollout_samples, axis=0)
    # (beam_w*bf*rollout_samples, depth)
    tiled_rollout = np.tile(rollout_oh_idx, (beam_width_x_bf, 1))
    # (beam_w*bf*rollout_samples, num_rand_ohs)

    all_oh_sets = np.concatenate((rep_prefix, tiled_rollout), axis=1).astype(np.int32)

    log_fidelities = compute_log_fidelities(all_oh_sets, table)
    score_matrix   = log_fidelities.reshape(beam_width_x_bf, rollout_samples)

    if heuristic_percentile >= 100.0:
        scores = np.max(score_matrix, axis=1, keepdims=True)
    else:
        scores = np.percentile(score_matrix, heuristic_percentile, axis=1, keepdims=True)

    return scores


def run_beam_search(
    possible_idx_matrix: np.ndarray,
    branching_factor: int,
    total_num_regions: int,
    beam_width: int,
    rollout_samples: int,
    region_starts: np.ndarray,
    rng: np.random.Generator,
    table: LigationTable,
    overhang_len: int = 4,
    heuristic_percentile: float = 100.0,
    verbose: bool = True,
) -> tuple[Optional[list], Optional[float], Optional[float], Optional[list]]:
    """
    Beam search over possible overhang selections.

    Parameters
    ----------
    possible_idx_matrix : np.ndarray, shape (total_num_regions, branching_factor)
        Ligation-table row indices for each candidate overhang at each region.
    branching_factor : int
        Number of candidate overhangs per region (= regionlen - overhang_len + 1).
    total_num_regions : int
    beam_width : int
    rollout_samples : int
        0 → greedy mode; >0 → rollout mode.
    region_starts : np.ndarray
        0-indexed position of each candidate overhang region in the sequence.
    rng : np.random.Generator
    table : LigationTable
    overhang_len : int
    heuristic_percentile : float
        Passed through to :func:`batch_rollout_score`.
    verbose : bool
        Print per-iteration progress and final summary.

    Returns
    -------
    overhang_list : list[int] or None
        Ligation-table row indices of the selected overhangs (in order).
    best_log_fidelity : float or None
    time_elapsed : float or None
    oh_start_coords : list[int] or None
        0-indexed absolute start positions of each selected overhang in the sequence.

    Returns (None, None, None, None) if no solution is found.
    """
    start_time = time.time()

    if verbose:
        if rollout_samples == 0:
            mode_str = "greedy (no lookahead)"
        else:
            pct = f"p{heuristic_percentile:.0f}"
            mode_str = f"rollout (n={rollout_samples}, heuristic={pct})"
        print(
            f"\nStarting beam search — mode={mode_str}, "
            f"beam_width={beam_width}, regions={total_num_regions}\n"
        )

    # If sequence fits in one oligo, no splits are needed
    if total_num_regions == 0:
        if verbose:
            print("Sequence fits within a single oligo — no splits required.")
        return [], 0.0, 0.0, []

    # Beam: list of (neg_score, depth, oh_row_idx_list, oh_offset_within_region_list)
    # neg_score is negated so that Python's min() acts as argmax.
    beam: list[tuple] = [(0.0, 0, [], [])] * beam_width
    nodes_expanded = 0

    while beam:
        current_depth = beam[0][1]

        # Goal check
        if current_depth == total_num_regions:
            neg_score, _, overhang_list, oh_offsets = min(beam, key=lambda x: x[0])
            oh_start_coords = [
                int(region_starts[d]) + oh_offsets[d]
                for d in range(total_num_regions)
            ]
            elapsed = time.time() - start_time
            best_log_fid = -float(neg_score)

            if verbose:
                oh_strings = [table.row_overhangs[idx] for idx in overhang_list]
                print("\n" + "=" * 80)
                print("GOAL FOUND")
                print("=" * 80)
                print(f"Overhangs (sequence):        {oh_strings}")
                print(f"Overhang start coords (0-i): {oh_start_coords}")
                print(f"Final log-fidelity:          {best_log_fid:.6f}")
                print(f"Final fidelity:              {np.exp(best_log_fid):.6f}")
                print(f"Nodes expanded:              {nodes_expanded}")
                print(f"Total runtime:               {elapsed:.2f}s")
                print("=" * 80)

            return overhang_list, best_log_fid, elapsed, oh_start_coords

        # Progress logging
        if verbose and nodes_expanded > 0 and nodes_expanded % 50 == 0:
            best = -min(beam, key=lambda x: x[0])[0]

            if rollout_samples == 0:
                print(
                    f"  expanded={nodes_expanded:4d} | beam={len(beam)} | "
                    # removing best mean log fidelity tracking here because not comparable in greedy heuristic case
                    #f"best_log_fid={float(best):.5f} | "
                    f"elapsed={time.time()-start_time:.1f}s"
                )
            else:
                print(
                    f"  expanded={nodes_expanded:4d} | beam={len(beam)} | "
                    f"best_mean_log_fid={float(best):.5f} | "
                    f"elapsed={time.time()-start_time:.1f}s"
                )

        # Expand entire beam at once
        # shape: (beam_width, current_depth)
        beam_prefix_mtrx = np.array([b[2] for b in beam], dtype=np.int32)

        # Each beam node spawns branching_factor children
        # shape: (beam_width × branching_factor, current_depth)
        expanded_prefix = np.repeat(beam_prefix_mtrx, branching_factor, axis=0)

        # Row indices of the new overhang candidates at this depth
        next_possible = possible_idx_matrix[current_depth]
        next_oh_idx   = np.tile(next_possible, beam_width)

        # shape: (beam_width × branching_factor, current_depth + 1)
        candidate_prefix_mtrx = np.concatenate(
            (expanded_prefix, next_oh_idx[:, None]), axis=1
        )

        nodes_expanded += beam_width

        # score the candidates so that you can evaluate them
        scores = batch_rollout_score(
            possible_idx_matrix,
            candidate_prefix_mtrx,
            total_num_regions,
            beam_width,
            rollout_samples,
            rng,
            table,
            heuristic_percentile=heuristic_percentile,
        )  # (beam_w × bf, 1)

        # build the next beam
        candidates = []
        for i, score in enumerate(scores):
            parent_idx = i // branching_factor
            oh_offset  = i  % branching_factor
            new_offsets = beam[parent_idx][3] + [oh_offset]
            candidates.append((
                -float(score[0]), # neg_score (lower = better for min())
                current_depth + 1,
                candidate_prefix_mtrx[i].tolist(),
                new_offsets,
            ))

        candidates.sort(key=lambda x: x[0])
        beam = candidates[:beam_width]

    if verbose:
        print("No solution found.")
    return None, None, None, None
