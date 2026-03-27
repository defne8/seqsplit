"""
Command-line interface for seqsplit.

Usage examples
--------------
# Run overhang search in greedy mode with a built-in ligation table
seqsplit sequences.fna --table potapov2018_T4_18h_25C

# Rollout mode with a custom table
seqsplit sequences.fna --table-path my_table.csv --mode rollout --rollout-samples 100

# More pessimistic rollout heuristic (98th percentile instead of max) – generally not recommended
seqsplit sequences.fna --table potapov2018_T4_18h_25C \\
    --mode rollout --rollout-samples 100 --heuristic-percentile 98

# Allow for larger oligos and consider wider candidate overhang regions
seqsplit sequences.fna --table potapov2018_T4_18h_25C \\
    --max-oligo-len 300 --region-len 25 --overhang-len 4

# List bundled tables
seqsplit --list-tables
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

from .tables import load_ligation_table, load_builtin_table, list_builtin_tables
from .sequence import get_all_possible_idx_matrices
from .search import run_beam_search


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="seqsplit",
        description=(
            "Split DNA sequences at optimal ligation sites for synthesis."
            "Outputs a CSV with selected overhangs and split coordinates."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    p.add_argument(
        "fna",
        nargs="?",
        metavar="FNA_FILE",
        help="Path to input DNA sequences in FASTA / FNA format.",
    )

    # ---- Ligation table (mutually exclusive) ----
    tbl = p.add_mutually_exclusive_group()
    tbl.add_argument(
        "--table",
        metavar="NAME",
        help=(
            "Name of a bundled ligation table. "
            "Run --list-tables to see available names."
        ),
    )
    tbl.add_argument(
        "--table-path",
        metavar="CSV",
        help=(
            "Path to a custom ligation frequency CSV. "
            "See docs/ligation_table_format.md for the required format."
        ),
    )

    # ---- Core parameters ----
    p.add_argument(
        "--max-oligo-len",
        type=int,
        default=250,
        metavar="NT",
        help="Maximum allowed oligo length in nt (default: %(default)s).",
    )
    p.add_argument(
        "--region-len",
        type=int,
        default=20,
        metavar="NT",
        help=(
            "Width of each candidate overhang region in nt (default: %(default)s). "
            "There are (region-len − overhang-len + 1) candidate overhangs per region."
        ),
    )
    p.add_argument(
        "--overhang-len",
        type=int,
        default=4,
        metavar="NT",
        help=(
            "Overhang length in nt (default: %(default)s). "
            "This must match the length of overhangs in the ligation frequencies table."
        ),
    )
    p.add_argument(
        "--beam-width",
        type=int,
        default=100,
        metavar="N",
        help="Beam width (number of partial paths kept alive in the search) (default: %(default)s).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        metavar="INT",
        help="Random seed for reproducibility (default: %(default)s).",
    )

    # ---- Search mode ----
    p.add_argument(
        "--mode",
        choices=["greedy", "rollout"],
        default="greedy",
        help=(
            "Search mode. 'greedy': score by current-prefix fidelity only "
            "(fast, good default). 'rollout': score by heuristic of future fidelity "
            "via random completions (slower, not generally recommended). "
            "(default: %(default)s)"
        ),
    )

    # ---- Rollout-specific arguments ----
    rollout = p.add_argument_group(
        "rollout options",
        "Only used when --mode rollout is set.",
    )
    rollout.add_argument(
        "--rollout-samples",
        type=int,
        default=100,
        metavar="N",
        help="Number of random rollouts used to evaluate each candidate (default: %(default)s).",
    )
    rollout.add_argument(
        "--heuristic-percentile",
        type=float,
        default=100.0,
        metavar="PCT",
        help=(
            "Percentile of rollout fidelities used as the beam-search heuristic. "
            "100 = maximum / best fidelity of the set."
            "Lower values, e.g. 98, are more pessimistic heuristics. (default: %(default)s)"
        ),
    )

    # ---- Output ----
    p.add_argument(
        "--output",
        "-o",
        metavar="CSV",
        help=(
            "Output CSV path (default: <input_stem>.seqsplit_results.csv). "
            "Rows are appended in real time so partial results are preserved "
            "if the run is interrupted."
        ),
    )
    p.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress per-sequence progress output.",
    )

    # ---- Utility ----
    p.add_argument(
        "--list-tables",
        action="store_true",
        help="Print available bundled ligation tables.",
    )
    p.add_argument("--version", action="version", version="%(prog)s 0.1.0")

    return p


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_args(args: argparse.Namespace) -> Optional[str]:
    """Return an error string if args are invalid, else None."""
    if args.list_tables:
        return None

    if args.fna is None:
        return "FNA_FILE is required (or use --list-tables if just interested in viewing the bundled ligation frequency tables)."
    if not os.path.exists(args.fna):
        return f"File not found: {args.fna}"
    if args.table is None and args.table_path is None:
        return "A ligation table is required: use --table NAME or --table-path CSV."
    if args.overhang_len < 1:
        return "--overhang-len must be >= 1."
    if args.region_len < args.overhang_len:
        return "--region-len must be >= --overhang-len."
    if args.max_oligo_len <= args.region_len:
        return "--max-oligo-len must be > --region-len."
    if args.beam_width < 1:
        return "--beam-width must be >= 1."
    if args.mode == "rollout" and args.rollout_samples < 1:
        return "--rollout-samples must be >= 1 in rollout mode."
    if not (0 < args.heuristic_percentile <= 100):
        return "--heuristic-percentile must be in (0, 100]."
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # ---- --list-tables ----
    if args.list_tables:
        tables = list_builtin_tables()
        if tables:
            print("Bundled ligation tables:")
            for name in tables:
                print(f"  {name}")
        else:
            print(
                "No tables are currently bundled.\n"
                "Place a CSV in seqsplit/data/ and register it in "
                "seqsplit/tables.py:BUILTIN_TABLES."
            )
        return 0

    # ---- Validate ----
    err = _validate_args(args)
    if err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    # ---- Load ligation table ----
    try:
        if args.table_path:
            if not args.quiet:
                print(f"Loading ligation table: {args.table_path}")
            table = load_ligation_table(
                args.table_path, overhang_len=args.overhang_len
            )
        else:
            if not args.quiet:
                print(f"Loading built-in table:  {args.table}")
            table = load_builtin_table(args.table, overhang_len=args.overhang_len)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error loading ligation table: {exc}", file=sys.stderr)
        return 1

    branching_factor = args.region_len - args.overhang_len + 1
    rollout_samples  = args.rollout_samples if args.mode == "rollout" else 0

    if not args.quiet:
        print(f"\nParameters")
        print(f"  input            : {args.fna}")
        print(f"  max_oligo_len    : {args.max_oligo_len} nt")
        print(f"  region_len        : {args.region_len} nt  "
              f"({branching_factor} candidates / region)")
        print(f"  overhang_len     : {args.overhang_len} nt")
        print(f"  beam_width       : {args.beam_width}")
        print(f"  mode             : {args.mode}")
        if args.mode == "rollout":
            print(f"  rollout_samples       : {rollout_samples}")
            print(f"  heuristic percentile  : p{args.heuristic_percentile:.0f}")
        print()

    # ---- Build index matrices ----
    if not args.quiet:
        print(f"Building overhang candidate matrices representing search tree from '{args.fna}'...")
    try:
        all_matrices = get_all_possible_idx_matrices(
            args.fna,
            table.kmer_enc_to_row_idx,
            oh_region_len=args.region_len,
            overhang_len=args.overhang_len,
            max_oligo_len=args.max_oligo_len,
        )
    except Exception as exc:
        print(f"Error reading input file: {exc}", file=sys.stderr)
        return 1

    n_seqs = len(all_matrices)
    if not args.quiet:
        print(f"  {n_seqs} sequence(s) loaded.\n")

    # ---- Output CSV ----
    out_path = args.output or (
        os.path.splitext(args.fna)[0] + ".seqsplit_results.csv"
    )
    _init_output_csv(out_path)
    if not args.quiet:
        print(f"Results → {out_path}\n")

    # ---- Run search ----
    rng = np.random.default_rng(args.seed)
    errors = 0

    for i, (header, (mtrx, region_starts, seq_len)) in enumerate(
        all_matrices.items(), start=1
    ):
        if not args.quiet:
            short_header = header[:72] + ("..." if len(header) > 72 else "")
            print(f"[{i}/{n_seqs}] {short_header}")

        oh_list, log_fid, runtime, oh_coords = run_beam_search(
            possible_idx_matrix=mtrx,
            branching_factor=branching_factor,
            total_num_regions=mtrx.shape[0],
            beam_width=args.beam_width,
            rollout_samples=rollout_samples,
            region_starts=region_starts,
            rng=rng,
            table=table,
            overhang_len=args.overhang_len,
            heuristic_percentile=args.heuristic_percentile,
            verbose=not args.quiet,
        )

        if oh_list is None:
            print(f"  WARNING: no solution found for '{header}'", file=sys.stderr)
            errors += 1
            continue

        oh_strings = [table.row_overhangs[idx] for idx in oh_list]

        row = {
            "seq_header":        header,
            "seq_len_nt":        seq_len,
            "num_fragments":     len(oh_strings) + 1,
            "best_log_fidelity": log_fid,
            "best_fidelity":     float(np.exp(log_fid)),
            "overhangs":         str(oh_strings),
            "overhang_start_coords": str(oh_coords),
            "runtime_s":         f"{runtime:.2f}",
        }
        pd.DataFrame([row]).to_csv(out_path, mode="a", header=False, index=False)

    print(f"\nDone. {n_seqs - errors}/{n_seqs} sequences written to {out_path}")
    return 0 if errors == 0 else 1


def _init_output_csv(path: str) -> None:
    """Create the output CSV with a header row if it does not already exist."""
    if not os.path.exists(path):
        pd.DataFrame(
            columns=[
                "seq_header",
                "seq_len_nt",
                "num_fragments",
                "best_log_fidelity",
                "best_fidelity",
                "overhangs",
                "overhang_start_coords",
                "runtime_s",
            ]
        ).to_csv(path, index=False)


if __name__ == "__main__":
    sys.exit(main())
