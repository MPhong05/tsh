"""FASTA parsing, alignment validation, end-trimming, and gap/ambiguity statistics."""

from dataclasses import dataclass
from pathlib import Path

from phylo.models import SequenceRecord

CANONICAL_BASES = frozenset("ACGT")
RNA_BASES = frozenset("U")
IUPAC_AMBIGUOUS = frozenset("RYSWKMBDHVN")
GAP_CHAR = "-"
VALID_ALIGNMENT_CHARS = CANONICAL_BASES | RNA_BASES | IUPAC_AMBIGUOUS | frozenset(GAP_CHAR)


@dataclass(frozen=True)
class SequenceStats:
    """Per-sequence character composition statistics."""

    id: str
    length: int
    gap_count: int
    gap_ratio: float
    ambiguous_count: int
    ambiguous_ratio: float
    n_count: int
    valid_acgt_count: int


@dataclass(frozen=True)
class AlignmentStats:
    """Summary statistics for a multiple sequence alignment."""

    num_sequences: int
    alignment_length: int
    total_cells: int
    gap_count: int
    gap_ratio: float
    ambiguous_count: int
    ambiguous_ratio: float
    n_count: int
    per_sequence: list[SequenceStats]


def _validate_records_nonempty_and_aligned(records: list[SequenceRecord]) -> int:
    """Validate that records are non-empty and all share the same length."""
    if not records:
        raise ValueError("Alignment contains no sequences.")
    expected_len = len(records[0].sequence)
    if expected_len == 0:
        raise ValueError(f"Sequence '{records[0].id}' is empty.")
    for rec in records[1:]:
        if len(rec.sequence) != expected_len:
            raise ValueError(
                f"Aligned sequences must have equal length: '{records[0].id}' has length "
                f"{expected_len}, but '{rec.id}' has length {len(rec.sequence)}."
            )
    return expected_len


def parse_fasta_str(content: str) -> list[SequenceRecord]:
    """Parse aligned sequences from a FASTA-formatted string.

    Normalizes sequences to uppercase, strips internal whitespace, checks for
    valid FASTA headers/characters, rejects duplicate IDs, and verifies that all
    sequences share the same alignment length.
    """
    if not content:
        raise ValueError("FASTA input is empty.")
    content = content.lstrip("\ufeff")
    if not content.strip():
        raise ValueError("FASTA input is empty.")

    records: list[SequenceRecord] = []
    seen_ids: set[str] = set()
    current_id: str | None = None
    current_desc: str = ""
    seq_chunks: list[str] = []

    def _finalize_current() -> None:
        if current_id is None:
            return
        sequence = "".join(seq_chunks)
        if not sequence:
            raise ValueError(f"Sequence '{current_id}' has no sequence data.")
        invalid_chars = sorted(set(sequence) - VALID_ALIGNMENT_CHARS)
        if invalid_chars:
            raise ValueError(
                f"Sequence '{current_id}' contains invalid characters: {', '.join(invalid_chars)}."
            )
        records.append(
            SequenceRecord(id=current_id, description=current_desc, sequence=sequence)
        )

    for line_num, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            _finalize_current()
            header = line[1:].strip()
            if not header:
                raise ValueError(f"Empty FASTA header at line {line_num}.")
            parts = header.split(maxsplit=1)
            seq_id = parts[0]
            if seq_id in seen_ids:
                raise ValueError(f"Duplicate sequence ID '{seq_id}' at line {line_num}.")
            seen_ids.add(seq_id)
            current_id = seq_id
            current_desc = parts[1] if len(parts) > 1 else ""
            seq_chunks = []
        else:
            if current_id is None:
                raise ValueError(
                    f"Malformed FASTA at line {line_num}: sequence data before first '>' header."
                )
            cleaned = "".join(line.split()).upper()
            seq_chunks.append(cleaned)

    _finalize_current()
    _validate_records_nonempty_and_aligned(records)
    return records


def parse_fasta_file(path: str | Path) -> list[SequenceRecord]:
    """Read and parse an aligned FASTA file from disk."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"FASTA file not found: {file_path}")
    content = file_path.read_text(encoding="utf-8-sig")
    return parse_fasta_str(content)


def trim_ends(
    records: list[SequenceRecord],
    max_gap_ratio: float = 0.5,
) -> list[SequenceRecord]:
    """Trim leading and trailing alignment columns whose gap ratio exceeds max_gap_ratio."""
    if not 0.0 <= max_gap_ratio <= 1.0:
        raise ValueError(f"max_gap_ratio must be between 0.0 and 1.0, got {max_gap_ratio}.")
    aln_len = _validate_records_nonempty_and_aligned(records)
    num_seqs = len(records)

    def _col_gap_ratio(col_idx: int) -> float:
        gaps = sum(1 for rec in records if rec.sequence[col_idx] == GAP_CHAR)
        return gaps / num_seqs

    start = 0
    while start < aln_len and _col_gap_ratio(start) > max_gap_ratio:
        start += 1

    end = aln_len - 1
    while end >= start and _col_gap_ratio(end) > max_gap_ratio:
        end -= 1

    if start > end:
        raise ValueError(
            f"All alignment columns have gap ratio > {max_gap_ratio:.2f}; nothing remains after trimming."
        )

    return [
        SequenceRecord(
            id=rec.id,
            description=rec.description,
            sequence=rec.sequence[start : end + 1],
        )
        for rec in records
    ]


def compute_alignment_stats(records: list[SequenceRecord]) -> AlignmentStats:
    """Compute alignment-wide and per-sequence gap and ambiguity statistics."""
    aln_len = _validate_records_nonempty_and_aligned(records)
    num_seqs = len(records)
    total_cells = num_seqs * aln_len

    per_sequence: list[SequenceStats] = []
    total_gaps = 0
    total_ambig = 0
    total_n = 0

    for rec in records:
        seq = rec.sequence.upper()
        gap_count = seq.count(GAP_CHAR)
        n_count = seq.count("N")
        ambig_count = sum(1 for ch in seq if ch in IUPAC_AMBIGUOUS)
        valid_acgt = sum(1 for ch in seq if ch in CANONICAL_BASES)

        total_gaps += gap_count
        total_ambig += ambig_count
        total_n += n_count

        per_sequence.append(
            SequenceStats(
                id=rec.id,
                length=aln_len,
                gap_count=gap_count,
                gap_ratio=gap_count / aln_len,
                ambiguous_count=ambig_count,
                ambiguous_ratio=ambig_count / aln_len,
                n_count=n_count,
                valid_acgt_count=valid_acgt,
            )
        )

    return AlignmentStats(
        num_sequences=num_seqs,
        alignment_length=aln_len,
        total_cells=total_cells,
        gap_count=total_gaps,
        gap_ratio=total_gaps / total_cells,
        ambiguous_count=total_ambig,
        ambiguous_ratio=total_ambig / total_cells,
        n_count=total_n,
        per_sequence=per_sequence,
    )
