"""
Polyethylene (PE) Genetic Algorithm Optimization Package (v2).

Implements the v2 architecture:
- Fixed 10-unit modular genotype (PESegment) separated from RDKit phenotype
- Direct midpoint-carbon & stereochemical SMILES compilation (no regex back-parsing)
- Indexed Multiset-Safe PMX crossover
- Two-stage Hybrid Scramble + Intra-Unit Parameter Creep mutation
- Canonical-deduplicated Linear Rank Selection (s=1.5) + 1-Elite Anchor & Hall-of-Fame
- Simplified position-sensitive thermal stress & melt processability fitness evaluation
"""

from codebase.PE.representation import (
    ALLOWED_BACKBONE_CARBONS,
    ALLOWED_BEND_DIRECTIONS,
    ALLOWED_BRANCH_LENGTHS,
    MAX_UNITS,
    MIN_ACTIVE_UNITS,
    BendDirection,
    PERepresentation,
    PESegment,
)
from codebase.PE.validator import PEValidator
from codebase.PE.fitness import CFDExtruderHook, PEFitnessEvaluator
from codebase.PE.ga_generator import HallOfFame, PEGAGenerator
from codebase.PE.visualizer import PEVisualizer

__all__ = [
    "MAX_UNITS",
    "MIN_ACTIVE_UNITS",
    "ALLOWED_BACKBONE_CARBONS",
    "ALLOWED_BRANCH_LENGTHS",
    "ALLOWED_BEND_DIRECTIONS",
    "BendDirection",
    "PESegment",
    "PERepresentation",
    "PEValidator",
    "CFDExtruderHook",
    "PEFitnessEvaluator",
    "HallOfFame",
    "PEGAGenerator",
    "PEVisualizer",
]
