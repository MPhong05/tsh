"""Tests for FASTA parsing, validation, trimming, and sample datasets."""

from pathlib import Path

import pytest

from phylo.io_fasta import (
    compute_alignment_stats,
    parse_fasta_file,
    parse_fasta_str,
    trim_ends,
)

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_parse_fasta_str_normalizes_uppercase_and_multiline() -> None:
    raw = """
    >seq1 first sequence
    acgt
    acgt
    >seq2 second sequence
    acga
    tcgt
    """
    records = parse_fasta_str(raw)
    assert len(records) == 2
    assert records[0].id == "seq1"
    assert records[0].description == "first sequence"
    assert records[0].sequence == "ACGTACGT"
    assert records[1].id == "seq2"
    assert records[1].sequence == "ACGATCGT"


def test_parse_fasta_handles_utf8_bom(tmp_path: Path) -> None:
    bom_fasta = "\ufeff>seq1\nACGTACGT\n>seq2\nACGATCGT\n"
    records_str = parse_fasta_str(bom_fasta)
    assert [r.id for r in records_str] == ["seq1", "seq2"]
    assert [r.sequence for r in records_str] == ["ACGTACGT", "ACGATCGT"]

    bom_file = tmp_path / "bom_sample.fasta"
    bom_file.write_bytes(b"\xef\xbb\xbf>seq1\nACGTACGT\n>seq2\nACGATCGT\n")
    records_file = parse_fasta_file(bom_file)
    assert [r.id for r in records_file] == ["seq1", "seq2"]
    assert [r.sequence for r in records_file] == ["ACGTACGT", "ACGATCGT"]


@pytest.mark.parametrize(
    "bad_fasta",
    [
        "",
        "   \n\t  ",
        "ACGTACGT\n>seq1\nACGTACGT\n",
        ">\nACGT\n",
        ">seq1\n\n>seq2\nACGT\n",
        ">seq1\nACGT\n>seq1\nACGA\n",
        ">seq1\nACGT\n>seq2\nACGT1\n",
        ">seq1\nACGT\n>seq2\nACG\n",
    ],
)
def test_parse_fasta_str_invalid_inputs(bad_fasta: str) -> None:
    with pytest.raises(ValueError):
        parse_fasta_str(bad_fasta)


def test_parse_fasta_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_fasta_file(tmp_path / "missing.fasta")


def test_compute_alignment_stats_gaps_and_iupac() -> None:
    raw = """>s1
ACGT-NR
>s2
AC--TYN
>s3
ACGT-AC
"""
    records = parse_fasta_str(raw)
    stats = compute_alignment_stats(records)
    assert stats.num_sequences == 3
    assert stats.alignment_length == 7
    assert stats.total_cells == 21
    assert stats.gap_count == 4
    assert stats.gap_ratio == pytest.approx(4 / 21)
    assert stats.n_count == 2
    assert stats.ambiguous_count == 4  # N, R in s1; Y, N in s2
    assert stats.ambiguous_ratio == pytest.approx(4 / 21)
    assert stats.per_sequence[0].valid_acgt_count == 4
    assert stats.per_sequence[1].gap_count == 2


def test_trim_ends_removes_terminal_gap_columns_only() -> None:
    raw = """>s1
--AC-GT---
>s2
--AC-GT--A
>s3
A-AC-GT---
>s4
--AC-GT---
"""
    # Col 0: 3/4 gaps (0.75 > 0.5) -> trim
    # Col 1: 4/4 gaps (1.0 > 0.5) -> trim
    # Col 2..6: AC-GT (col 4 is internal gap 1.0, must stay!)
    # Col 7..8: 4/4 gaps -> trim
    # Col 9: 3/4 gaps -> trim
    records = parse_fasta_str(raw)
    trimmed = trim_ends(records, max_gap_ratio=0.5)
    assert [r.sequence for r in trimmed] == ["AC-GT", "AC-GT", "AC-GT", "AC-GT"]


def test_trim_ends_validation_errors() -> None:
    records = parse_fasta_str(">s1\n----\n>s2\n----\n")
    with pytest.raises(ValueError):
        trim_ends(records, max_gap_ratio=1.5)
    with pytest.raises(ValueError):
        trim_ends(records, max_gap_ratio=0.5)


def test_sample_datasets_load_and_meet_expectations() -> None:
    clock = parse_fasta_file(SAMPLES_DIR / "clock_equal.fasta")
    non_clock = parse_fasta_file(SAMPLES_DIR / "non_clock_fast.fasta")
    rrna = parse_fasta_file(SAMPLES_DIR / "16s_rrna_demo.fasta")

    assert 6 <= len(clock) <= 8
    assert len(clock[0].sequence) >= 250

    assert 4 <= len(non_clock) <= 6
    assert len(non_clock[0].sequence) >= 400

    assert 8 <= len(rrna) <= 12
    rrna_stats = compute_alignment_stats(rrna)
    assert rrna_stats.gap_count > 0
    assert rrna_stats.ambiguous_count > 0

    trimmed_rrna = trim_ends(rrna, max_gap_ratio=0.5)
    assert len(trimmed_rrna[0].sequence) < len(rrna[0].sequence)
