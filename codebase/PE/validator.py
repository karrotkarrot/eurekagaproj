"""
PE Chemical Validator, Canonicalizer, and Structural Classifier Module (v2).

Uses RDKit for valence sanitization, Isomeric Canonical SMILES generation,
tertiary carbon detection via SMARTS ([CH1]([#6])([#6])[#6]), and PE class
classification (HDPE / LLDPE / LDPE), with graceful fallbacks if RDKit is absent.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

try:
    from rdkit import Chem
except ImportError:
    Chem = None

from codebase.PE.representation import MAX_UNITS, MIN_ACTIVE_UNITS, PERepresentation

TERTIARY_CARBON_SMARTS = "[CH1]([#6])([#6])[#6]"
_TERTIARY_PATTERN = Chem.MolFromSmarts(TERTIARY_CARBON_SMARTS) if Chem is not None else None


class PEValidator:
    """Validator, canonicalizer, and structural classifier for PE polymer candidates."""

    @staticmethod
    def validate_smiles(smiles: str) -> bool:
        """Checks whether a SMILES string represents a chemically valid molecule."""
        if not smiles or not isinstance(smiles, str):
            return False
        if Chem is None:
            if smiles.count("(") != smiles.count(")") or "C" not in smiles:
                return False
            if re.search(r"C(\([^)]+\)){4,}", smiles):
                return False
            return True
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return False
            Chem.SanitizeMol(mol)
            return True
        except Exception:
            return False

    @staticmethod
    def canonicalize(smiles: str) -> Optional[str]:
        """Converts a valid SMILES string to its unique Isomeric Canonical SMILES."""
        if not smiles:
            return None
        if Chem is None:
            return smiles.strip()
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            Chem.SanitizeMol(mol)
            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        except Exception:
            return None

    @staticmethod
    def validate_and_canonicalize(smiles: str) -> Tuple[bool, Optional[str]]:
        """Validates and canonicalizes a SMILES string in a single call."""
        if not PEValidator.validate_smiles(smiles):
            return False, None
        canon = PEValidator.canonicalize(smiles)
        return (canon is not None), canon

    @staticmethod
    def validate_representation(pe: PERepresentation) -> Tuple[bool, Optional[str]]:
        """Validates both the 10-unit genotype constraints and compiled SMILES."""
        if not isinstance(pe, PERepresentation):
            return False, None
        if len(pe.segments) != MAX_UNITS or pe.num_active_units < MIN_ACTIVE_UNITS:
            return False, None
        return PEValidator.validate_and_canonicalize(pe.to_smiles())

    @staticmethod
    def count_carbons_and_tertiary(smiles: str) -> Tuple[int, int]:
        """Returns (total_carbons, num_tertiary_carbons) using RDKit SMARTS or fallback."""
        if Chem is None:
            total_c = smiles.count("C") + smiles.count("c")
            num_tert = smiles.count("(")
            return total_c, num_tert

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 0, 0
        total_c = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6)
        num_tert = (
            len(mol.GetSubstructMatches(_TERTIARY_PATTERN))
            if _TERTIARY_PATTERN is not None
            else 0
        )
        return total_c, num_tert

    @staticmethod
    def classify_pe_structure(
        pe: PERepresentation,
        num_tertiary: int,
        total_carbons: int,
    ) -> str:
        """
        Classifies a PE structure into HDPE, LLDPE, or LDPE based on branching
        topology (branch density and presence of long-chain branches, LCB >= 8C).
        """
        branch_ratio = (num_tertiary / total_carbons) if total_carbons > 0 else 0.0
        has_lcb = any(seg.is_branched and seg.branch_length >= 8 for seg in pe.active_segments)

        if num_tertiary == 0 or (branch_ratio < 0.015 and not has_lcb):
            return "HDPE"
        if has_lcb or branch_ratio >= 0.085:
            return "LDPE"
        return "LLDPE"
