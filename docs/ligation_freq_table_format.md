# Ligation Frequency Table Format

This document describes the CSV format expected by `--table-path` and by the
`seqsplit.tables.load_ligation_table()` function.

---

## Overview

A ligation frequency table quantifies how efficiently pairs of DNA overhangs
ligate under a given set of experimental conditions (enzyme, temperature,
incubation duration, etc.). The values can be derived from multiplexed ligation
fidelity assays such as those of Potapov *et al.* (2018, *ACS Synth. Biol.*).

`seqsplit` uses the table to score how well a proposed set of overhangs will
assemble — specifically, how selectively each overhang ligates to its intended
partner rather than to any other overhang in the reaction.

---

## File format

The table must be a **comma-separated values (CSV)** file with the following
structure:

```
Overhang,AAAA,AAAC,AAAG,...,TTTT
TTTT,1120,3,44,...,0
GTTT,2,4172,4,...,0
...
AAAA,0,0,0,...,1120
```

### Columns

| Column | Description |
|--------|-------------|
| `Overhang` | **Required.** This column contains the overhang DNA sequence for each row. Must be the first column. |
| One column per overhang | The remaining columns represent all 4^overhang_len possible ligation partners. Each column header is an overhang DNA sequence. |

- Column names and the `Overhang` column values must be **uppercase DNA strings
  using only the characters A, C, G, T**.
- Every possible k-mer of the chosen overhang length must appear — i.e. all
  **4^k** sequences for k-nt overhangs. For 4-nt overhangs this means 256 rows
  and 256 data columns.

### Values

Each cell `[row_oh, col_oh]` contains the ligation frequency (count or
normalised score) for the junction where `row_oh` ligates to `col_oh`.

- Values must be **non-negative** integers.

---

## Citation

If you use the bundled ligation frequency data from Potapov *et al.*, please cite:

> Potapov V, *et al.* (2018). **Comprehensive Profiling of Four Base Overhang
> Ligation Fidelity by T4 DNA Ligase and Application to DNA Assembly.**
> *ACS Synthetic Biology*, 7(11), 2665–2674.
> https://doi.org/10.1021/acssynbio.8b00333
