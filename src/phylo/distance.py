"""Genetic distance matrix computation (p-distance and Jukes-Cantor JC69)."""

import math
from dataclasses import dataclass

import numpy as np

from phylo.io_fasta import _validate_records_nonempty_and_aligned
from phylo.models import SequenceRecord

_ACGT_BYTES = (ord("A"), ord("C"), ord("G"), ord("T"))


@dataclass
class DistanceResult:
    """Pairwise genetic distance matrix and alignment comparison metadata."""

    labels: list[str]
    matrix: np.ndarray
    p_matrix: np.ndarray
    valid_sites: np.ndarray
    metric: str
    gap_mode: str
    total_columns: int
    complete_columns: int
    warnings: list[str]


def _encode_alignment(records: list[SequenceRecord]) -> tuple[np.ndarray, np.ndarray]:
    """Encode aligned sequences into an ASCII byte array and an {A,C,G,T} boolean mask."""
    aln_len = _validate_records_nonempty_and_aligned(records)
    num_seqs = len(records)
    byte_matrix = np.empty((num_seqs, aln_len), dtype=np.uint8)
    for idx, rec in enumerate(records):
        byte_matrix[idx] = np.frombuffer(rec.sequence.upper().encode("ascii"), dtype=np.uint8)
    valid_mask = (
        (byte_matrix == _ACGT_BYTES[0])
        | (byte_matrix == _ACGT_BYTES[1])
        | (byte_matrix == _ACGT_BYTES[2])
        | (byte_matrix == _ACGT_BYTES[3])
    )
    return byte_matrix, valid_mask


def compute_distance_matrix(
    records: list[SequenceRecord],
    metric: str = "jc",
    gap_mode: str = "pairwise",
    strict_jc: bool = False,
) -> DistanceResult:
    """Compute a symmetric pairwise genetic distance matrix from aligned sequences.

    Parameters
    ----------
    records:
        Aligned sequence records of equal non-zero length.
    metric:
        Distance metric: ``"p"`` for uncorrected p-distance or ``"jc"`` for Jukes-Cantor.
    gap_mode:
        Handling of gaps and non-{A,C,G,T} characters: ``"pairwise"`` (pair-specific
        deletion) or ``"complete"`` (global column deletion across all sequences).
    strict_jc:
        If True and ``metric == "jc"``, raise ``ValueError`` when ``p >= 0.75``;
        if False, set those entries to ``np.nan`` and record a warning.
    """
    metric_norm = metric.lower()
    if metric_norm not in {"p", "jc"}:
        raise ValueError(f"Unsupported metric '{metric}'. Expected 'p' or 'jc'.")

    gap_mode_norm = gap_mode.lower()
    if gap_mode_norm not in {"pairwise", "complete"}:
        raise ValueError(f"Unsupported gap_mode '{gap_mode}'. Expected 'pairwise' or 'complete'.")

    byte_matrix, valid_mask = _encode_alignment(records)
    num_seqs, total_cols = byte_matrix.shape
    labels = [rec.id for rec in records]

    complete_mask = valid_mask.all(axis=0)
    complete_cols = int(complete_mask.sum())

    p_matrix = np.zeros((num_seqs, num_seqs), dtype=np.float64)
    dist_matrix = np.zeros((num_seqs, num_seqs), dtype=np.float64)
    valid_sites = np.zeros((num_seqs, num_seqs), dtype=np.int64)
    warnings: list[str] = []

    if gap_mode_norm == "complete":
        if complete_cols == 0:
            raise ValueError(
                "No valid {A, C, G, T} columns remain across all sequences under complete deletion."
            )
        sub_bytes = byte_matrix[:, complete_mask]
        np.fill_diagonal(valid_sites, complete_cols)

        for i in range(num_seqs):
            if i + 1 < num_seqs:
                diffs = (sub_bytes[i] != sub_bytes[i + 1 :]).sum(axis=1)
                p_vals = diffs / float(complete_cols)
                p_matrix[i, i + 1 :] = p_vals
                p_matrix[i + 1 :, i] = p_vals
                valid_sites[i, i + 1 :] = complete_cols
                valid_sites[i + 1 :, i] = complete_cols
    else:
        for i in range(num_seqs):
            valid_sites[i, i] = int(valid_mask[i].sum())
            for j in range(i + 1, num_seqs):
                pair_mask = valid_mask[i] & valid_mask[j]
                l_valid = int(pair_mask.sum())
                if l_valid == 0:
                    raise ValueError(
                        f"No valid {{A, C, G, T}} sites shared between '{labels[i]}' and '{labels[j]}'."
                    )
                n_diff = int((byte_matrix[i, pair_mask] != byte_matrix[j, pair_mask]).sum())
                p_val = n_diff / float(l_valid)
                p_matrix[i, j] = p_matrix[j, i] = p_val
                valid_sites[i, j] = valid_sites[j, i] = l_valid

    if metric_norm == "p":
        dist_matrix = p_matrix.copy()
    else:
        for i in range(num_seqs):
            for j in range(i + 1, num_seqs):
                p_val = float(p_matrix[i, j])
                if p_val >= 0.75:
                    if strict_jc:
                        raise ValueError(
                            f"Jukes-Cantor distance undefined for ({labels[i]}, {labels[j]}): "
                            f"p-distance={p_val:.6f} >= 0.75."
                        )
                    dist_matrix[i, j] = dist_matrix[j, i] = np.nan
                    warnings.append(
                        f"Pair ({labels[i]}, {labels[j]}): p-distance = {p_val:.4f} >= 0.75 "
                        "(JC69 saturation); distance set to NaN."
                    )
                elif p_val == 0.0:
                    dist_matrix[i, j] = dist_matrix[j, i] = 0.0
                else:
                    d_jc = -0.75 * math.log(1.0 - (4.0 / 3.0) * p_val)
                    dist_matrix[i, j] = dist_matrix[j, i] = d_jc

    return DistanceResult(
        labels=labels,
        matrix=dist_matrix,
        p_matrix=p_matrix,
        valid_sites=valid_sites,
        metric=metric_norm,
        gap_mode=gap_mode_norm,
        total_columns=total_cols,
        complete_columns=complete_cols,
        warnings=warnings,
    )
