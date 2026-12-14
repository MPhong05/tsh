"""Phylogenetic tree workbench core package."""

from phylo.algorithms import neighbor_joining, upgma, wpgma
from phylo.benchmark import BenchmarkResult, paired_wilcoxon_test, run_benchmark
from phylo.distance import DistanceResult, compute_distance_matrix
from phylo.io_fasta import (
    AlignmentStats,
    SequenceStats,
    compute_alignment_stats,
    parse_fasta_file,
    parse_fasta_str,
    trim_ends,
)
from phylo.metrics import RobinsonFouldsResult, profile_algorithm, robinson_foulds
from phylo.models import MergeStep, SequenceRecord, TreeNode, TreeResult
from phylo.simulator import generate_random_tree, simulate_sequences
from phylo.tree_utils import (
    extract_unrooted_splits,
    midpoint_root,
    patristic_distance_matrix,
    to_newick,
)

__all__ = [
    "AlignmentStats",
    "BenchmarkResult",
    "DistanceResult",
    "MergeStep",
    "RobinsonFouldsResult",
    "SequenceRecord",
    "SequenceStats",
    "TreeNode",
    "TreeResult",
    "compute_alignment_stats",
    "compute_distance_matrix",
    "extract_unrooted_splits",
    "generate_random_tree",
    "midpoint_root",
    "neighbor_joining",
    "paired_wilcoxon_test",
    "parse_fasta_file",
    "parse_fasta_str",
    "patristic_distance_matrix",
    "profile_algorithm",
    "robinson_foulds",
    "run_benchmark",
    "simulate_sequences",
    "to_newick",
    "trim_ends",
    "upgma",
    "wpgma",
]
