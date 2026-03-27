"""
Python API for seqsplit.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .tables import LigationTable
from .sequence import get_all_possible_idx_matrices
from .search import run_beam_search


def split_fna(
    fna_path: str,
    table: LigationTable,
    *,
    max_oligo_len: int = 250,
    region_len: int = 20,
    overhang_len: int = 4,
    beam_width: int = 100,
    mode: str = "greedy",
    rollout_samples: int = 100,
    heuristic_percentile: float = 100.0,
    seed: int = 42,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """
    Split all sequences in a FASTA/FNA file at optimal ligation sites.

    Parameters
    ----------
    fna_path : str
        Path to input FASTA/FNA file.
    table : LigationTable
        Loaded ligation frequency table. Obtain via
        :func:`~seqsplit.tables.load_ligation_table` or
        :func:`~seqsplit.tables.load_builtin_table`.
    max_oligo_len : int
        Maximum allowed oligo/fragment length in nt.
    region_len : int
        Width of each candidate overhang region.
        ``region_len - overhang_len + 1`` candidate overhangs are evaluated
        per region.
    overhang_len : int
        Overhang length in nt. Must match the ligation table.
    beam_width : int
        Number of partial paths kept alive in the beam.
    mode : {'greedy', 'rollout'}
        'greedy' scores by current-prefix fidelity only (fast, recommended).
        'rollout' uses random completions as a lookahead heuristic.
    rollout_samples : int
        Number of random rollouts used to evaluate each candidate (rollout
        mode only).
    heuristic_percentile : float
        Percentile of rollout scores used as the heuristic to guide the search.
        100 → max (default), 98 → more pessimistic heuristic, etc.
    seed : ints
        NumPy random seed for reproducibility.
    verbose : bool
        Print per-sequence progress.

    Returns
    -------
    list of dicts with keys:
        * ``header``           – header string of sequence from FASTA/FNA
        * ``seq_len``          – sequence length in nt
        * ``num_fragments``    – number of fragments produced
        * ``overhangs``        – list of overhang DNA strings
        * ``oh_row_indices``   – list of ligation-table row indices
        * ``oh_start_coords``  – list of 0-indexed overhang start positions
        * ``log_fidelity``     – best log-fidelity
        * ``fidelity``         – best fidelity (exp of log_fidelity)
        * ``runtime_s``        – wall-clock time for this sequence
    """
    if mode not in ("greedy", "rollout"):
        raise ValueError(f"mode must be 'greedy' or 'rollout', got '{mode}'.")
    if overhang_len != table.overhang_len:
        raise ValueError(
            f"overhang_len={overhang_len} does not match the loaded table "
            f"(table.overhang_len={table.overhang_len})."
        )

    branching_factor = region_len - overhang_len + 1
    n_rollouts = rollout_samples if mode == "rollout" else 0
    rng = np.random.default_rng(seed)

    all_matrices = get_all_possible_idx_matrices(
        fna_path,
        table.kmer_enc_to_row_idx,
        oh_region_len=region_len,
        overhang_len=overhang_len,
        max_oligo_len=max_oligo_len,
    )

    results = []
    for header, (mtrx, region_starts, seq_len) in all_matrices.items():
        oh_list, log_fid, runtime, oh_coords = run_beam_search(
            possible_idx_matrix=mtrx,
            branching_factor=branching_factor,
            total_num_regions=mtrx.shape[0],
            beam_width=beam_width,
            rollout_samples=n_rollouts,
            region_starts=region_starts,
            rng=rng,
            table=table,
            overhang_len=overhang_len,
            heuristic_percentile=heuristic_percentile,
            verbose=verbose,
        )

        if oh_list is None:
            results.append({"header": header, "error": "no solution found"})
            continue

        oh_strings = [table.row_overhangs[idx] for idx in oh_list]
        results.append(
            {
                "header": header,
                "seq_len": seq_len,
                "num_fragments": len(oh_strings) + 1,
                "overhangs": oh_strings,
                "oh_row_indices": oh_list,
                "oh_start_coords": oh_coords,
                "log_fidelity": float(log_fid),
                "fidelity": float(np.exp(log_fid)),
                "runtime_s": float(runtime),
            }
        )

    return results
