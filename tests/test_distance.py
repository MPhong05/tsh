"""Unit tests for p-distance and Jukes-Cantor genetic distance computation."""

import math
from pathlib import Path

import numpy as np
import pytest

from phylo.distance import compute_distance_matrix
from phylo.io_fasta import parse_fasta_file
from phylo.models import SequenceRecord

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def _make_records(seqs: dict[str, str]) -> list[SequenceRecord]:
    return [SequenceRecord(id=k, description="", sequence=v) for k, v in seqs.items()]


def test_hand_calculated_p_and_jc_distances() -> None:
    records = _make_records(
        {
            "A": "ACGTACGTAC",
            "B": "ACGTACGTAA",  # 1/10 = 0.1
            "C": "ACGGTCGTAC",  # 2/10 = 0.2 vs A, 3/10 = 0.3 vs B
        }
    )
    res_p = compute_distance_matrix(records, metric="p", gap_mode="pairwise")
    assert res_p.labels == ["A", "B", "C"]
    assert res_p.warnings == []
    assert np.allclose(np.diag(res_p.matrix), 0.0)
    assert np.allclose(res_p.matrix, res_p.matrix.T)
    assert res_p.matrix[0, 1] == pytest.approx(0.1)
    assert res_p.matrix[0, 2] == pytest.approx(0.2)
    assert res_p.matrix[1, 2] == pytest.approx(0.3)

    res_jc = compute_distance_matrix(records, metric="jc", gap_mode="pairwise")
    assert np.allclose(np.diag(res_jc.matrix), 0.0)
    assert np.allclose(res_jc.matrix, res_jc.matrix.T)
    assert res_jc.matrix[0, 1] == pytest.approx(-0.75 * math.log(1.0 - (4.0 / 3.0) * 0.1))
    assert res_jc.matrix[0, 2] == pytest.approx(-0.75 * math.log(1.0 - (4.0 / 3.0) * 0.2))
    assert res_jc.matrix[1, 2] == pytest.approx(-0.75 * math.log(1.0 - (4.0 / 3.0) * 0.3))


def test_identical_sequences_yield_zero() -> None:
    records = _make_records({"S1": "acgtacgt", "S2": "ACGTACGT"})
    res_p = compute_distance_matrix(records, metric="p")
    res_jc = compute_distance_matrix(records, metric="jc")
    assert np.array_equal(res_p.matrix, np.zeros((2, 2)))
    assert np.array_equal(res_jc.matrix, np.zeros((2, 2)))
    assert not math.copysign(1.0, res_jc.matrix[0, 1]) < 0
    assert res_jc.warnings == []


def test_completely_different_sequences_p_and_jc_saturation() -> None:
    records = _make_records({"S1": "AAAA", "S2": "CCCC"})
    res_p = compute_distance_matrix(records, metric="p")
    assert res_p.matrix[0, 1] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="p-distance=1.000000 >= 0.75"):
        compute_distance_matrix(records, metric="jc", strict_jc=True)

    res_jc_warn = compute_distance_matrix(records, metric="jc", strict_jc=False)
    assert np.isnan(res_jc_warn.matrix[0, 1])
    assert np.isnan(res_jc_warn.matrix[1, 0])
    assert res_jc_warn.matrix[0, 0] == 0.0
    assert len(res_jc_warn.warnings) == 1
    assert "S1" in res_jc_warn.warnings[0] and "S2" in res_jc_warn.warnings[0]


def test_exact_boundary_p_075() -> None:
    # 3 differences out of 4 positions -> p = 0.75 exactly
    records = _make_records({"S1": "AAAA", "S2": "ACCC"})
    res_p = compute_distance_matrix(records, metric="p")
    assert res_p.matrix[0, 1] == pytest.approx(0.75)

    with pytest.raises(ValueError, match="0.75"):
        compute_distance_matrix(records, metric="jc", strict_jc=True)

    res_jc = compute_distance_matrix(records, metric="jc", strict_jc=False)
    assert np.isnan(res_jc.matrix[0, 1])
    assert np.isnan(res_jc.matrix[1, 0])
    assert len(res_jc.warnings) == 1


def test_pairwise_vs_complete_deletion_with_gaps_and_iupac() -> None:
    # Col 0: A, A, A (valid all)
    # Col 1: C, -, C (gap in S2)
    # Col 2: G, G, N (IUPAC N in S3)
    # Col 3: T, A, T (valid all; S2 differs from S1 and S3)
    # Col 4: A, A, U (RNA U excluded from strict {A,C,G,T})
    records = _make_records(
        {
            "S1": "ACGTA",
            "S2": "A-GAA",
            "S3": "ACNTU",
        }
    )

    pw = compute_distance_matrix(records, metric="p", gap_mode="pairwise")
    # S1 vs S2: cols 0,2,3,4 valid (4 sites), 1 diff (col 3) -> 0.25
    # S1 vs S3: cols 0,1,3 valid (3 sites), 0 diff -> 0.0
    # S2 vs S3: cols 0,3 valid (2 sites), 1 diff (col 3) -> 0.5
    assert pw.valid_sites[0, 1] == 4
    assert pw.valid_sites[0, 2] == 3
    assert pw.valid_sites[1, 2] == 2
    assert pw.matrix[0, 1] == pytest.approx(0.25)
    assert pw.matrix[0, 2] == pytest.approx(0.0)
    assert pw.matrix[1, 2] == pytest.approx(0.5)
    assert pw.complete_columns == 2

    comp = compute_distance_matrix(records, metric="p", gap_mode="complete")
    # Only cols 0 and 3 are valid across all 3 sequences
    assert np.all(comp.valid_sites == 2)
    assert comp.matrix[0, 1] == pytest.approx(0.5)
    assert comp.matrix[0, 2] == pytest.approx(0.0)
    assert comp.matrix[1, 2] == pytest.approx(0.5)


def test_zero_valid_sites_raises_value_error() -> None:
    disjoint = _make_records({"S1": "AC--", "S2": "--GT"})
    with pytest.raises(ValueError, match="No valid"):
        compute_distance_matrix(disjoint, metric="p", gap_mode="pairwise")
    with pytest.raises(ValueError, match="No valid"):
        compute_distance_matrix(disjoint, metric="p", gap_mode="complete")

    partial_complete_fail = _make_records({"S1": "AC-", "S2": "-GT", "S3": "A-T"})
    with pytest.raises(ValueError, match="complete deletion"):
        compute_distance_matrix(partial_complete_fail, metric="jc", gap_mode="complete")


def test_invalid_arguments_and_samples() -> None:
    records = _make_records({"S1": "ACGT", "S2": "ACGA"})
    with pytest.raises(ValueError, match="metric"):
        compute_distance_matrix(records, metric="k2p")
    with pytest.raises(ValueError, match="gap_mode"):
        compute_distance_matrix(records, gap_mode="ignore")

    for fname in ("clock_equal.fasta", "non_clock_fast.fasta", "16s_rrna_demo.fasta"):
        sample = parse_fasta_file(SAMPLES_DIR / fname)
        res = compute_distance_matrix(sample, metric="jc", gap_mode="pairwise")
        assert res.matrix.shape == (len(sample), len(sample))
        assert np.allclose(np.diag(res.matrix), 0.0)
        assert np.allclose(res.matrix, res.matrix.T, equal_nan=True)
        assert res.warnings == []
