"""
Loading and management of ligation frequency tables.

A ligation table is an N×N matrix of overhang-pair ligation counts, where N is
the number of distinct k-mer overhangs (4^k for k-nt overhangs). See
docs/ligation_table_format.md for the full CSV specification.
"""

from __future__ import annotations

import importlib.resources
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


BASE_TO_INT = np.zeros(256, dtype=np.uint8)
BASE_TO_INT[ord("A")] = 0
BASE_TO_INT[ord("C")] = 1
BASE_TO_INT[ord("G")] = 2
BASE_TO_INT[ord("T")] = 3


# ---------------------------------------------------------------------------------------
# Bundled table registry
# ---------------------------------------------------------------------------------------
# To add a new bundled table: drop the CSV into seqsplit/data/ and add an entry here.

BUILTIN_TABLES: dict[str, str] = {
    "potapov2018_T4_01h_25C": "potapov2018_T4_01h_25C_4nt_oh_ligation_freqs.csv",
    "potapov2018_T4_01h_37C": "potapov2018_T4_01h_37C_4nt_oh_ligation_freqs.csv",
    "potapov2018_T4_18h_25C": "potapov2018_T4_18h_25C_4nt_oh_ligation_freqs.csv",
    "potapov2018_T4_18h_37C": "potapov2018_T4_18h_37C_4nt_oh_ligation_freqs.csv",
    "potapov2018_T7_18h_25C": "potapov2018_T7_18h_25C_4nt_oh_ligation_freqs.csv",
    "potapov2018_T7_18h_37C": "potapov2018_T7_18h_37C_4nt_oh_ligation_freqs.csv",
}


@dataclass
class LigationTable:
    """
    A loaded ligation frequency table together with all derived lookup arrays.

    Attributes
    ----------
    name : str
        Descriptive name (e.g. 'potapov2018_T4_18h_25C').
    overhang_len : int
        Length of overhangs covered (e.g. 4 for 4-nt overhangs).
    lig_freqs_mtrx : np.ndarray, shape (N, N), dtype uint16
        Raw ligation count matrix indexed [row overhang, column overhang].
        N should be equal to 4^overhang_len.
    row_overhangs : list[str]
        Overhang sequences corresponding to row indices.
    col_overhangs : list[str]
        Overhang sequences corresponding to column indices.
    oh_to_row_idx : dict[str, int]
    oh_to_col_idx : dict[str, int]
    rev_comp_row_idx_map : np.ndarray, shape (N,), dtype int32
        Maps row index i → row index of reverse complement of overhang i.
    row_col_idx_map : np.ndarray, shape (N,), dtype int32
        Maps row index i → column index of overhang i.
    kmer_enc_to_row_idx : np.ndarray, shape (4^overhang_len,), dtype int32
        Maps integer k-mer encoding → row index in lig_freqs_mtrx.
    """

    name: str
    overhang_len: int
    lig_freqs_mtrx: np.ndarray
    row_overhangs: list[str]
    col_overhangs: list[str]
    oh_to_row_idx: dict[str, int]
    oh_to_col_idx: dict[str, int]
    rev_comp_row_idx_map: np.ndarray
    row_col_idx_map: np.ndarray
    kmer_enc_to_row_idx: np.ndarray


def _get_rev_comp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def load_ligation_table(
    path: str | Path,
    name: str | None = None,
    overhang_len: int | None = None,
) -> LigationTable:
    """
    Load a ligation frequency table from a CSV file.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file. See docs/ligation_table_format.md for format.
    name : str, optional
        Table name; defaults to the file stem.
    overhang_len : int, optional
        Expected overhang length. If this does not match the provided table,
        a ValueError is raised.

    Returns
    -------
    LigationTable
    """
    path = Path(path)
    if name is None:
        name = path.stem

    df = pd.read_csv(path)

    if "Overhang" not in df.columns:
        raise ValueError(
            f"Ligation table CSV must contain an 'Overhang' column "
            f"(see docs/ligation_table_format.md). Got columns: {df.columns.tolist()}"
        )

    oh_index_df = df.set_index("Overhang")
    lig_freqs_mtrx = oh_index_df.to_numpy().astype("uint16")

    row_overhangs: list[str] = oh_index_df.index.tolist()
    col_overhangs: list[str] = oh_index_df.columns.tolist()

    # Infer and validate overhang length
    inferred_len = len(row_overhangs[0])
    if not all(len(oh) == inferred_len for oh in row_overhangs):
        raise ValueError("All row overhangs must have the same length.")

    if overhang_len is not None and overhang_len != inferred_len:
        raise ValueError(
            f"--overhang-len={overhang_len} does not match the overhang length "
            f"in '{path.name}' (table has {inferred_len}-nt overhangs). "
        )

    # Index dicts
    oh_to_row_idx = {oh: i for i, oh in enumerate(row_overhangs)}
    oh_to_col_idx = {oh: j for j, oh in enumerate(col_overhangs)}

    # Reverse-complement lookup maps (indexed by row index)
    n_rows = len(row_overhangs)
    rev_comp_row_idx_map = np.zeros(n_rows, dtype=np.int32)
    row_col_idx_map = np.zeros(n_rows, dtype=np.int32)

    for oh, idx in oh_to_row_idx.items():
        rc = _get_rev_comp(oh)
        if rc not in oh_to_row_idx:
            raise ValueError(
                f"Reverse complement '{rc}' of overhang '{oh}' is not present "
                f"in the table rows. The table must contain all 4^{overhang_len} "
                f"k-mers (see docs/ligation_table_format.md)."
            )
        rev_comp_row_idx_map[idx] = oh_to_row_idx[rc]
        row_col_idx_map[idx] = oh_to_col_idx[oh]

    # k-mer integer encoding → row index
    n_kmers = 4 ** overhang_len
    kmer_enc_to_row_idx = np.empty(n_kmers, dtype=np.int32)
    for kmer_str, idx in oh_to_row_idx.items():
        val = 0
        for base in kmer_str:
            val = (val << 2) | int(BASE_TO_INT[ord(base)])
        kmer_enc_to_row_idx[val] = idx

    return LigationTable(
        name=name,
        overhang_len=overhang_len,
        lig_freqs_mtrx=lig_freqs_mtrx,
        row_overhangs=row_overhangs,
        col_overhangs=col_overhangs,
        oh_to_row_idx=oh_to_row_idx,
        oh_to_col_idx=oh_to_col_idx,
        rev_comp_row_idx_map=rev_comp_row_idx_map,
        row_col_idx_map=row_col_idx_map,
        kmer_enc_to_row_idx=kmer_enc_to_row_idx,
    )


def list_builtin_tables() -> list[str]:
    """Return names of all bundled ligation tables."""
    return list(BUILTIN_TABLES.keys())


def load_builtin_table(name: str, overhang_len: int | None = None) -> LigationTable:
    """
    Load a bundled ligation table by name.

    Parameters
    ----------
    name : str
        One of the names returned by :func:`list_builtin_tables`.
    overhang_len : int, optional
        Passed through to :func:`load_ligation_table` for validation.
    """
    if name not in BUILTIN_TABLES:
        raise ValueError(
            f"Unknown built-in table '{name}'. "
            f"Available tables: {list(BUILTIN_TABLES.keys())}. "
            f"Use --table-path to supply a custom CSV."
        )

    filename = BUILTIN_TABLES[name]
    try:
        pkg = importlib.resources.files("seqsplit.data").joinpath(filename)
        with importlib.resources.as_file(pkg) as p:
            return load_ligation_table(p, name=name, overhang_len=overhang_len)
    except (FileNotFoundError, TypeError):
        raise FileNotFoundError(
            f"Built-in table '{name}' ('{filename}') was not found in the package data. "
            f"Copy the CSV into seqsplit/data/ and reinstall, or use --table-path."
        )
