"""Core dataclasses for the phylogenetic workbench."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SequenceRecord:
    """A single aligned sequence record parsed from FASTA."""

    id: str
    description: str
    sequence: str


@dataclass
class TreeNode:
    """A node in a phylogenetic tree."""

    name: str
    children: list[tuple["TreeNode", float]] = field(default_factory=list)
    height: float = 0.0
    is_leaf: bool = False


@dataclass
class MergeStep:
    """Snapshot of a single clustering or neighbor-joining merge step."""

    step_index: int
    active_labels: list[str]
    distance_matrix: np.ndarray
    q_matrix: np.ndarray | None
    merged_pair: tuple[str, str]
    new_node_label: str
    branch_lengths: tuple[float, float]
    formula_note: str


@dataclass
class TreeResult:
    """Complete reconstruction output including trace and resource usage."""

    algorithm: str
    root: TreeNode
    is_rooted: bool
    newick: str
    steps: list[MergeStep]
    runtime_ms: float
    peak_memory_kb: float
