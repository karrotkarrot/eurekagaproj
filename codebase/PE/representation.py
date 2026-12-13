"""
PE (Polyethylene) Polymer Representation Engine (v2).

Separates the Genotype (fixed 10-slot array of immutable PESegment objects) from
the Phenotype (deterministic Isomeric SMILES, SELFIES, and RDKit Mol).

Key v2 architectural improvements over v1:
1. Fixed 10-unit modular array (PESegment, frozen=True) with `active` flag for
   variable polymer length (3..10 active segments) while keeping crossover slots aligned.
2. Direct midpoint-carbon branch attachment & stereochemical direction mapping
   ('straight', 'left' -> [C@H], 'right' -> [C@@H]), eliminating v1's lossy
   regex back-parsing (from_smiles()).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import List, Literal, Optional, Sequence, Tuple

try:
    import selfies as sf
except ImportError:
    sf = None


MAX_UNITS: int = 10
MIN_ACTIVE_UNITS: int = 3

ALLOWED_BACKBONE_CARBONS: Tuple[int, ...] = (2, 3, 4, 5, 6, 8, 10)
ALLOWED_BRANCH_LENGTHS: Tuple[int, ...] = (0, 1, 2, 4, 6, 8, 12)
ALLOWED_BEND_DIRECTIONS: Tuple[str, ...] = ("straight", "left", "right")

BendDirection = Literal["straight", "left", "right"]


@dataclass(frozen=True)
class PESegment:
    """
    Represents 1 of the 10 modular units along the PE polymer chain.

    Frozen (immutable) so segments are directly hashable for Indexed Multiset-Safe
    PMX mapping tables and genotype deduplication.
    """

    active: bool = True
    backbone_carbons: int = 4
    branch_length: int = 0
    bend_direction: BendDirection = "straight"

    def __post_init__(self) -> None:
        if self.backbone_carbons < 2:
            raise ValueError(f"backbone_carbons must be >= 2, got {self.backbone_carbons}")
        if self.branch_length < 0:
            raise ValueError(f"branch_length must be >= 0, got {self.branch_length}")
        if self.bend_direction not in ALLOWED_BEND_DIRECTIONS:
            raise ValueError(
                f"bend_direction must be one of {ALLOWED_BEND_DIRECTIONS}, got {self.bend_direction!r}"
            )

    @property
    def is_branched(self) -> bool:
        """True if this segment is active and carries a side branch."""
        return self.active and self.branch_length > 0

    @property
    def total_carbons(self) -> int:
        """Total carbon atoms contributed by this unit."""
        if not self.active:
            return 0
        return self.backbone_carbons + self.branch_length

    def to_smiles_fragment(self, is_last_active: bool = False) -> str:
        """
        Deterministically compiles this segment into a SMILES fragment.

        When branched, attaches the alkyl side chain directly to the segment's
        midpoint backbone carbon with explicit stereochemical direction:
        - 'left'     -> [C@H](C...)
        - 'right'    -> [C@@H](C...)
        - 'straight' -> C(C...)

        For 2-carbon backbones on the last active unit, attaches to the first
        carbon so that the previous segment's carbon and this unit's trailing
        carbon form a genuine tertiary carbon center.
        """
        if not self.active:
            return ""
        if self.branch_length == 0:
            return "C" * self.backbone_carbons

        if self.backbone_carbons == 2 and is_last_active:
            left_len = 0
            right_len = 1
        else:
            left_len = self.backbone_carbons // 2
            right_len = self.backbone_carbons - left_len - 1

        left_str = "C" * left_len
        right_str = "C" * right_len
        branch_str = "C" * self.branch_length

        if self.bend_direction == "left":
            center_str = f"[C@H]({branch_str})"
        elif self.bend_direction == "right":
            center_str = f"[C@@H]({branch_str})"
        else:
            center_str = f"C({branch_str})"

        return f"{left_str}{center_str}{right_str}"

    def to_selfies_fragment(self, is_last_active: bool = False) -> str:
        """Encodes this segment's SMILES fragment into SELFIES for syntactic verification."""
        smiles = self.to_smiles_fragment(is_last_active=is_last_active)
        if not smiles:
            return ""
        if sf is None:
            return f"[SEG:{smiles}]"
        try:
            return sf.encoder(smiles)
        except Exception:
            clean = smiles.replace("[C@@H]", "C").replace("[C@H]", "C")
            return sf.encoder(clean)

    def short_code(self) -> str:
        """Compact readable descriptor for tables and visualizations."""
        if not self.active:
            return "OFF"
        if self.branch_length == 0:
            return f"C{self.backbone_carbons}"
        bend_char = {"straight": "S", "left": "L", "right": "R"}[self.bend_direction]
        return f"C{self.backbone_carbons}-B{self.branch_length}{bend_char}"

    @classmethod
    def random(
        cls,
        rng: Optional[random.Random] = None,
        active_prob: float = 0.80,
        branch_prob: float = 0.40,
    ) -> "PESegment":
        """Generates a random PESegment from the allowed discrete parameter space."""
        r = rng if rng is not None else random
        active = r.random() < active_prob
        backbone_carbons = r.choice(ALLOWED_BACKBONE_CARBONS)
        if r.random() < branch_prob:
            branch_length = r.choice(ALLOWED_BRANCH_LENGTHS[1:])
            bend_direction = r.choice(ALLOWED_BEND_DIRECTIONS)
        else:
            branch_length = 0
            bend_direction = "straight"
        return cls(
            active=active,
            backbone_carbons=backbone_carbons,
            branch_length=branch_length,
            bend_direction=bend_direction,  # type: ignore[arg-type]
        )


class PERepresentation:
    """
    Fixed 10-unit PE polymer chromosome container.

    Maintains `segments` of strictly length `MAX_UNITS` (10) with at least
    `MIN_ACTIVE_UNITS` (3) active slots. Compiles deterministically to Isomeric
    SMILES and SELFIES without lossy regex back-parsing.
    """

    def __init__(self, segments: Sequence[PESegment]):
        if len(segments) != MAX_UNITS:
            raise ValueError(
                f"PERepresentation requires exactly {MAX_UNITS} PESegment slots, got {len(segments)}"
            )
        self.segments: List[PESegment] = list(segments)
        self._enforce_min_active()

    def _enforce_min_active(self) -> None:
        """Ensures at least MIN_ACTIVE_UNITS segments are active."""
        active_count = sum(1 for seg in self.segments if seg.active)
        if active_count >= MIN_ACTIVE_UNITS:
            return
        needed = MIN_ACTIVE_UNITS - active_count
        for idx, seg in enumerate(self.segments):
            if not seg.active:
                self.segments[idx] = PESegment(
                    active=True,
                    backbone_carbons=seg.backbone_carbons,
                    branch_length=seg.branch_length,
                    bend_direction=seg.bend_direction,
                )
                needed -= 1
                if needed == 0:
                    break

    @property
    def active_segments(self) -> List[PESegment]:
        """Ordered list of currently active segments along the polymer chain."""
        return [seg for seg in self.segments if seg.active]

    @property
    def active_indices(self) -> List[int]:
        """Slot indices (0..9) of active segments."""
        return [idx for idx, seg in enumerate(self.segments) if seg.active]

    @property
    def num_active_units(self) -> int:
        return sum(1 for seg in self.segments if seg.active)

    @property
    def num_branched_units(self) -> int:
        return sum(1 for seg in self.segments if seg.is_branched)

    @property
    def total_backbone_carbons(self) -> int:
        return sum(seg.backbone_carbons for seg in self.segments if seg.active)

    @property
    def total_carbons(self) -> int:
        return sum(seg.total_carbons for seg in self.segments if seg.active)

    def to_smiles(self) -> str:
        """
        Deterministically compiles active PESegments into a full-chain Isomeric SMILES.
        Preserves exact branch positions and stereochemical bend tags (@/@@).
        """
        active = self.active_segments
        last_idx = len(active) - 1
        return "".join(
            seg.to_smiles_fragment(is_last_active=(idx == last_idx))
            for idx, seg in enumerate(active)
        )

    def to_selfies(self) -> str:
        """Encodes the compiled chain SMILES into SELFIES for syntactic verification."""
        smiles = self.to_smiles()
        if sf is None:
            return f"[CHAIN:{smiles}]"
        try:
            return sf.encoder(smiles)
        except Exception:
            clean = smiles.replace("[C@@H]", "C").replace("[C@H]", "C")
            return sf.encoder(clean)

    def to_segment_selfies(self) -> List[str]:
        """Returns per-active-segment SELFIES encodings."""
        active = self.active_segments
        last_idx = len(active) - 1
        return [
            seg.to_selfies_fragment(is_last_active=(idx == last_idx))
            for idx, seg in enumerate(active)
        ]

    def genotype_signature(self) -> Tuple[PESegment, ...]:
        """
        Hashable tuple of active segments representing the expressed polymer sequence.
        Used alongside Canonical Isomeric SMILES for fast phenotype deduplication.
        """
        return tuple(self.active_segments)

    def layout_summary(self) -> str:
        """Human-readable representation of the 10-slot segment layout."""
        return " | ".join(seg.short_code() for seg in self.segments)

    def active_layout_summary(self) -> str:
        """Human-readable representation of only the active segments in sequence order."""
        return " - ".join(seg.short_code() for seg in self.active_segments)

    def clone(self) -> "PERepresentation":
        """Returns a shallow copy (PESegment instances are immutable)."""
        return PERepresentation(list(self.segments))

    @classmethod
    def random(
        cls,
        rng: Optional[random.Random] = None,
        active_prob: float = 0.80,
        branch_prob: float = 0.40,
    ) -> "PERepresentation":
        """Creates a random 10-unit PE polymer individual."""
        r = rng if rng is not None else random
        segments = [
            PESegment.random(rng=r, active_prob=active_prob, branch_prob=branch_prob)
            for _ in range(MAX_UNITS)
        ]
        return cls(segments)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PERepresentation):
            return False
        return self.segments == other.segments

    def __repr__(self) -> str:
        return f"PERepresentation([{self.layout_summary()}])"
