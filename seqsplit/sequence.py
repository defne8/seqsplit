"""
Sequence utilities: base encoding, k-mer indexing, region placement, FASTA I/O.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


BASE_TO_INT = np.zeros(256, dtype=np.uint8)
BASE_TO_INT[ord("A")] = 0
BASE_TO_INT[ord("C")] = 1
BASE_TO_INT[ord("G")] = 2
BASE_TO_INT[ord("T")] = 3


def get_rev_comp(seq: str) -> str:
    """Return the reverse complement of a DNA string."""
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def encode_sequence(seq: str) -> np.ndarray:
    """
    Encode a DNA string as a uint8 array (A=0, C=1, G=2, T=3).

    The string should be uppercase ACGT format.
    """
    return BASE_TO_INT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


def compute_kmer_indices(encoded_seq: np.ndarray, k: int = 4) -> np.ndarray:
    """
    Compute integer encodings for all overlapping k-mers in *encoded_seq*.

    Parameters
    ----------
    encoded_seq : np.ndarray, dtype uint8
        Output of :func:`encode_sequence`.
    k : int
        K-mer length (same as overhang length).

    Returns
    -------
    np.ndarray, shape (len(encoded_seq) - k + 1,), dtype int32
    """
    windows = sliding_window_view(encoded_seq, k)
    powers  = (1 << (2 * np.arange(k - 1, -1, -1))).astype(np.int32)
    return (windows.astype(np.int32) * powers).sum(axis=1)


def compute_region_starts(
    seq_len: int,
    oh_region_len: int = 20,
    max_oligo_len: int = 250,
) -> np.ndarray:
    """
    Return evenly-spaced start positions for candidate overhang regions.

    Returns an **empty** array when the sequence already fits within a single
    oligo (i.e. ``seq_len <= max_oligo_len``), indicating that no split is
    required.

    Parameters
    ----------
    seq_len : int
    oh_region_len : int
        Width of each candidate region in nt. There are
        ``oh_region_len - overhang_len + 1`` candidate overhangs per region.
    max_oligo_len : int
        Oligo length limit.

    Returns
    -------
    np.ndarray, dtype int
        0-indexed start positions of each region.
    """
    if seq_len <= max_oligo_len:
        return np.array([], dtype=int)

    # Maximum distance between the start of one region and the start of the next,
    # such that the resulting fragment is always ≤ max_oligo_len.
    max_step = max_oligo_len - oh_region_len

    # Minimum number of regions to satisfy the max_step constraint.
    n_regions = int(np.ceil((seq_len - oh_region_len) / max_step)) - 1

    # Distribute remaining bases into equal gaps between / around regions.
    remaining = seq_len - n_regions * oh_region_len
    gap = remaining / (n_regions + 1)

    return np.array(
        [round(gap * (i + 1) + oh_region_len * i) for i in range(n_regions)],
        dtype=int,
    )


def build_possible_idx_matrix(
    seq: str,
    kmer_enc_to_row_idx: np.ndarray,
    oh_region_len: int = 20,
    overhang_len: int = 4,
    max_oligo_len: int = 250,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the matrix of ligation-table row indices for each candidate overhang
    position in every region.

    Parameters
    ----------
    seq : str
        DNA sequence (uppercase ACGT).
    kmer_enc_to_row_idx : np.ndarray
        From :attr:`LigationTable.kmer_enc_to_row_idx`.
    oh_region_len : int
        Candidate overhang region width.
    overhang_len : int
        Overhang (k-mer) length.
    max_oligo_len : int
        Oligo length limit.

    Returns
    -------
    possible_idx_matrix : np.ndarray, shape (n_regions, n_overhangs_per_region), dtype int32
        ``possible_idx_matrix[i, j]`` is the ligation-table row index of the
        j-th candidate overhang within region i.
    region_starts : np.ndarray, shape (n_regions,), dtype int
        0-indexed start position of each region in *seq*.
    """
    region_starts = compute_region_starts(len(seq), oh_region_len, max_oligo_len)
    encoded = encode_sequence(seq)

    n_regions = len(region_starts)
    n_overhangs = oh_region_len - overhang_len + 1
    possible_idx_matrix = np.zeros((n_regions, n_overhangs), dtype=np.int32)

    for i, start in enumerate(region_starts):
        region = encoded[start : start + oh_region_len]
        kmer_indices = compute_kmer_indices(region, overhang_len)
        possible_idx_matrix[i] = kmer_enc_to_row_idx[kmer_indices]

    return possible_idx_matrix, region_starts


def read_fna(filepath: str) -> Iterator[tuple[str, str]]:
    """
    Yield ``(header, sequence)`` pairs from a multi-record FASTA / FNA file.

    Sequences are upper-cased and concatenated across wrapped lines.
    """
    with open(filepath) as fh:
        header: str | None = None
        parts: list[str] = []
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts)
                header = line[1:]
                parts = []
            else:
                parts.append(line.upper())
        if header is not None:
            yield header, "".join(parts)


def get_all_possible_idx_matrices(
    filepath: str,
    kmer_enc_to_row_idx: np.ndarray,
    oh_region_len: int = 20,
    overhang_len: int = 4,
    max_oligo_len: int = 250,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """
    Build possible-index matrices for every sequence in a FASTA file.

    Returns
    -------
    dict mapping header → (possible_idx_matrix, region_starts, seq_len)
    """
    result: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    for header, seq in read_fna(filepath):
        matrix, region_starts = build_possible_idx_matrix(
            seq, kmer_enc_to_row_idx, oh_region_len, overhang_len, max_oligo_len
        )
        result[header] = (matrix, region_starts, len(seq))
    return result
