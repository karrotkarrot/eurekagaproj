"""
PE Fitness Evaluation Engine (v2 - Simplified Position-Sensitive Model).

Replaces v1's position-blind (Mn + total tertiary carbon ratio) score with a
clean, interpretable multi-objective fitness model that reflects:
1. Position-Sensitive Spatial Thermal Stress (S_thermal):
   Models non-uniform extruder heating (chain-end friction + core viscous
   shear hotspot) coupled with local segment vulnerability (tertiary BDE drop,
   end-defect penalty, adjacent-branch clustering penalty, alternating
   stereochemical short-branch buffer, and backbone spacer cushion).
2. Melt Processability & Branching/Viscosity Balance (S_process):
   Penalizes zero-branch ultra-high-viscosity linear chains (HDPE collapse) and
   excessive long-chain branching (LCB), steering toward controlled short-chain
   branching (LLDPE-like) within an optimal extrusion Tm window (112-128°C).
3. Molecular Weight Target Window (S_mn):
   Plateau/bell response around target_mn to reject both degraded oligomers and
   over-viscous heavy chains.
4. Pluggable CFDExtruderHook interface for future Phase 2B CFD-kMC integration.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
except ImportError:
    Chem = None
    Descriptors = None

from codebase.PE.representation import PERepresentation
from codebase.PE.validator import PEValidator


class CFDExtruderHook:
    """
    Placeholder strategy interface for Phase 2B CFD-kMC Extruder Simulation.

    Subclasses can override `evaluate_extrusion_retention` to return a retention
    score in [0.0, 1.0] computed from a 1D/3D extruder + Gillespie kMC solver.
    """

    def evaluate_extrusion_retention(self, pe: PERepresentation) -> Optional[float]:
        return None


class PEFitnessEvaluator:
    """Evaluates thermal survival, melt processability, and composite fitness for PE v2."""

    # Base per-segment cleavage vulnerability (reflects secondary ~410 vs tertiary ~390 kJ/mol BDE)
    LINEAR_BASE_VULNERABILITY: float = 0.025
    BRANCHED_BASE_VULNERABILITY: float = 0.085

    # Local structural vulnerability modifiers
    END_DEFECT_BASE: float = 0.030
    CLUSTER_PENALTY_PER_NEIGHBOR: float = 0.055
    ALT_STEREO_SCB_BUFFER: float = -0.025
    FIRST_STEREO_SCB_BUFFER: float = -0.012
    SAME_STEREO_PENALTY: float = 0.005
    LCB_ENTANGLEMENT_PENALTY: float = 0.045
    SPACER_CUSHION_PER_CARBON: float = -0.004

    # Optimal branching & processing targets (LLDPE-like recycling window)
    OPTIMAL_BRANCH_RATIO: float = 0.045
    BRANCH_RATIO_SIGMA: float = 0.030
    OPTIMAL_TM_LOW_C: float = 112.0
    OPTIMAL_TM_HIGH_C: float = 128.0

    def __init__(
        self,
        target_mn: float = 1000.0,
        w_thermal: float = 0.45,
        w_process: float = 0.30,
        w_mn: float = 0.25,
        w_cfd: float = 0.0,
        cfd_hook: Optional[CFDExtruderHook] = None,
    ):
        self.target_mn = float(target_mn)
        self.w_thermal = float(w_thermal)
        self.w_process = float(w_process)
        self.w_mn = float(w_mn)
        self.w_cfd = float(w_cfd)
        self.cfd_hook = cfd_hook

    @staticmethod
    def compute_spatial_stress_profile(num_active: int) -> Dict[str, List[float]]:
        """
        Computes simplified spatial thermal stress factors along K active units:
        - end_stress: peaks at chain ends (i=1, K) due to terminal friction & mobility
        - core_stress: peaks at chain center (x=0.5) due to trapped viscous shear heat
        - composite_stress H(i) = 1.0 + 0.45 * end_stress(i) + 0.55 * core_stress(i)
        - core_weight w_i in [0.7, 1.3]: center scission halves Mn, so weighs higher
        """
        if num_active <= 1:
            return {
                "positions": [0.5],
                "end_stress": [1.0],
                "core_stress": [1.0],
                "composite_stress": [2.0],
                "core_weight": [1.0],
            }

        positions: List[float] = []
        end_stress: List[float] = []
        core_stress: List[float] = []
        composite_stress: List[float] = []
        core_weight: List[float] = []

        for idx in range(num_active):
            x = idx / (num_active - 1)
            h_end = (2.0 * x - 1.0) ** 2
            h_core = math.exp(-((x - 0.5) ** 2) / (2.0 * (0.16 ** 2)))
            h_total = 1.0 + 0.45 * h_end + 0.55 * h_core
            w_core = 0.7 + 0.6 * (1.0 - abs(2.0 * x - 1.0))

            positions.append(x)
            end_stress.append(h_end)
            core_stress.append(h_core)
            composite_stress.append(h_total)
            core_weight.append(w_core)

        return {
            "positions": positions,
            "end_stress": end_stress,
            "core_stress": core_stress,
            "composite_stress": composite_stress,
            "core_weight": core_weight,
        }

    def evaluate_thermal_stress(self, pe: PERepresentation, mn: float) -> Dict[str, Any]:
        """
        Evaluates position-sensitive thermal survival S_thermal across active units.

        S_thermal = prod_{i=1..K} (1 - p(i))^{w_i}, where p(i) = clip(v_eff(i) * H(i), 0, 0.95).
        Reordering segments via PMX or Scramble directly changes S_thermal.
        """
        active = pe.active_segments
        k = len(active)
        profile = self.compute_spatial_stress_profile(k)

        vulnerabilities: List[float] = []
        scission_risks: List[float] = []
        survivals: List[float] = []

        end_defect = self.END_DEFECT_BASE * math.exp(-mn / 1200.0)
        last_branched_bend: Optional[str] = None
        thermal_survival = 1.0

        for idx, seg in enumerate(active):
            v = self.BRANCHED_BASE_VULNERABILITY if seg.is_branched else self.LINEAR_BASE_VULNERABILITY

            # 1. Terminal chain-end vulnerability
            if idx == 0 or idx == k - 1:
                v += end_defect

            # 2. Adjacent branch clustering & stereochemical / branch-length effects
            if seg.is_branched:
                prev_branched = idx > 0 and active[idx - 1].is_branched
                next_branched = idx < k - 1 and active[idx + 1].is_branched
                adj_branches = int(prev_branched) + int(next_branched)
                v += self.CLUSTER_PENALTY_PER_NEIGHBOR * adj_branches

                if seg.branch_length >= 8:
                    v += self.LCB_ENTANGLEMENT_PENALTY
                elif seg.branch_length in (1, 2, 4) and adj_branches == 0 and seg.bend_direction in ("left", "right"):
                    if last_branched_bend is None:
                        v += self.FIRST_STEREO_SCB_BUFFER
                    elif last_branched_bend != seg.bend_direction:
                        v += self.ALT_STEREO_SCB_BUFFER
                    else:
                        v += self.SAME_STEREO_PENALTY

                last_branched_bend = seg.bend_direction

            # 3. Backbone spacer cushion (longer CH2 spacers dissipate thermal energy)
            v += self.SPACER_CUSHION_PER_CARBON * (seg.backbone_carbons - 4)

            v_eff = max(0.005, min(0.45, v))
            p_scission = max(0.0, min(0.95, v_eff * profile["composite_stress"][idx]))
            seg_surv = 1.0 - p_scission

            vulnerabilities.append(v_eff)
            scission_risks.append(p_scission)
            survivals.append(seg_surv)

            thermal_survival *= seg_surv ** profile["core_weight"][idx]

        return {
            "thermal_survival_score": float(max(0.0, min(1.0, thermal_survival))),
            "degradation_risk_index": float(max(0.0, min(1.0, 1.0 - thermal_survival))),
            "segment_stress": profile["composite_stress"],
            "end_stress": profile["end_stress"],
            "core_stress": profile["core_stress"],
            "segment_vulnerability": vulnerabilities,
            "segment_scission_risk": scission_risks,
            "segment_survival": survivals,
        }

    def evaluate_processability(
        self,
        pe: PERepresentation,
        mn: float,
        total_carbons: int,
        num_tertiary: int,
    ) -> Dict[str, Any]:
        """
        Evaluates melt processability and branching/viscosity balance (S_process).

        Penalizes zero-branch linear rods (high zero-shear viscosity, poor shear
        thinning) and excessive long-chain branching, favoring controlled SCB
        structures inside the target extrusion melting window (112-128°C).
        """
        active = pe.active_segments
        branch_ratio = (num_tertiary / total_carbons) if total_carbons > 0 else 0.0
        num_lcb = sum(1 for seg in active if seg.is_branched and seg.branch_length >= 8)

        # Empirical physical property proxies
        estimated_crystallinity = max(
            35.0, min(88.0, 82.0 - 420.0 * branch_ratio - 3.5 * num_lcb)
        )
        estimated_density = max(
            0.910, min(0.968, 0.962 - 0.65 * branch_ratio - 0.005 * num_lcb)
        )
        estimated_tm_c = max(
            95.0,
            min(142.0, 135.0 - 180.0 * branch_ratio - 3.0 * num_lcb + min(6.0, mn / 400.0)),
        )

        # 1. Branching / viscosity balance score (penalizes pure linear HDPE collapse)
        if num_tertiary == 0:
            viscosity_balance = 0.25
        else:
            viscosity_balance = math.exp(
                -((branch_ratio - self.OPTIMAL_BRANCH_RATIO) ** 2)
                / (2.0 * (self.BRANCH_RATIO_SIGMA ** 2))
            )

        # 2. Extrusion melting-point window score [112°C, 128°C]
        if self.OPTIMAL_TM_LOW_C <= estimated_tm_c <= self.OPTIMAL_TM_HIGH_C:
            tm_window_score = 1.0
        else:
            delta_t = (
                self.OPTIMAL_TM_LOW_C - estimated_tm_c
                if estimated_tm_c < self.OPTIMAL_TM_LOW_C
                else estimated_tm_c - self.OPTIMAL_TM_HIGH_C
            )
            tm_window_score = math.exp(-((delta_t / 10.0) ** 2))

        # 3. Stereochemical free-volume balance on branched units
        branched_segs = [seg for seg in active if seg.is_branched]
        if not branched_segs:
            stereo_balance = 0.30
        else:
            left_cnt = sum(1 for seg in branched_segs if seg.bend_direction == "left")
            right_cnt = sum(1 for seg in branched_segs if seg.bend_direction == "right")
            chiral_cnt = left_cnt + right_cnt
            if chiral_cnt == 0:
                stereo_balance = 0.50
            else:
                chiral_frac = chiral_cnt / len(branched_segs)
                lr_symmetry = 1.0 - abs(left_cnt - right_cnt) / chiral_cnt
                stereo_balance = 0.50 + 0.30 * chiral_frac + 0.20 * lr_symmetry

        raw_process = (
            0.55 * viscosity_balance
            + 0.30 * tm_window_score
            + 0.15 * stereo_balance
            - 0.10 * num_lcb
        )
        processability_score = float(max(0.0, min(1.0, raw_process)))

        pe_class = PEValidator.classify_pe_structure(pe, num_tertiary, total_carbons)

        return {
            "branch_ratio": float(branch_ratio),
            "branches_per_1000c": float(branch_ratio * 1000.0),
            "num_lcb": int(num_lcb),
            "estimated_density": float(estimated_density),
            "estimated_crystallinity": float(estimated_crystallinity),
            "estimated_tm_c": float(estimated_tm_c),
            "pe_class": pe_class,
            "viscosity_balance_score": float(viscosity_balance),
            "tm_window_score": float(tm_window_score),
            "stereo_balance_score": float(stereo_balance),
            "processability_score": processability_score,
        }

    def evaluate_mn_window(self, mn: float) -> float:
        """
        Plateau/bell score peaking across [0.8 * target_mn, 1.4 * target_mn].
        Penalizes both low-Mn oligomers and overly viscous heavy chains.
        """
        mn_low = 0.8 * self.target_mn
        mn_high = 1.4 * self.target_mn
        if mn_low <= mn <= mn_high:
            return 1.0
        if mn < mn_low:
            sigma_low = max(1.0, 0.35 * self.target_mn)
            return float(math.exp(-(((mn - mn_low) / sigma_low) ** 2)))
        sigma_high = max(1.0, 0.50 * self.target_mn)
        return float(math.exp(-(((mn - mn_high) / sigma_high) ** 2)))

    def evaluate_properties(self, pe: PERepresentation) -> Dict[str, Any]:
        """Full evaluation pipeline for a PERepresentation individual."""
        is_valid, canon_smiles = PEValidator.validate_representation(pe)
        if not is_valid or canon_smiles is None:
            return {
                "valid": False,
                "canonical_smiles": "",
                "mn": 0.0,
                "total_carbons": 0,
                "num_tertiary_carbons": 0,
                "pe_class": "INVALID",
                "thermal_survival_score": 0.0,
                "degradation_risk_index": 1.0,
                "processability_score": 0.0,
                "mn_score": 0.0,
                "estimated_tm_c": 0.0,
                "estimated_density": 0.0,
                "estimated_crystallinity": 0.0,
                "fitness_score": -100.0,
            }

        # RDKit physical descriptors (with pure-Python alkane fallback)
        if Chem is not None and Descriptors is not None:
            mol = Chem.MolFromSmiles(canon_smiles)
            mn = float(Descriptors.MolWt(mol))
            total_carbons, num_tertiary = PEValidator.count_carbons_and_tertiary(canon_smiles)
        else:
            total_carbons, num_tertiary = PEValidator.count_carbons_and_tertiary(canon_smiles)
            mn = float((total_carbons * 12.011) + ((total_carbons * 2 + 2) * 1.008))

        thermal_info = self.evaluate_thermal_stress(pe, mn)
        process_info = self.evaluate_processability(pe, mn, total_carbons, num_tertiary)
        mn_score = self.evaluate_mn_window(mn)

        cfd_score: Optional[float] = None
        if self.cfd_hook is not None:
            cfd_score = self.cfd_hook.evaluate_extrusion_retention(pe)

        if cfd_score is not None and self.w_cfd > 0.0:
            total_w = self.w_thermal + self.w_process + self.w_mn + self.w_cfd
            composite_score = (
                self.w_thermal * thermal_info["thermal_survival_score"]
                + self.w_process * process_info["processability_score"]
                + self.w_mn * mn_score
                + self.w_cfd * float(max(0.0, min(1.0, cfd_score)))
            ) / total_w
        else:
            total_w = self.w_thermal + self.w_process + self.w_mn
            composite_score = (
                self.w_thermal * thermal_info["thermal_survival_score"]
                + self.w_process * process_info["processability_score"]
                + self.w_mn * mn_score
            ) / total_w

        result: Dict[str, Any] = {
            "valid": True,
            "canonical_smiles": canon_smiles,
            "mn": mn,
            "total_carbons": int(total_carbons),
            "num_tertiary_carbons": int(num_tertiary),
            "num_active_units": pe.num_active_units,
            "num_branched_units": pe.num_branched_units,
            "active_layout": pe.active_layout_summary(),
            "full_layout": pe.layout_summary(),
            "mn_score": float(mn_score),
            "cfd_retention_score": cfd_score,
            "fitness_score": float(composite_score),
        }
        result.update(thermal_info)
        result.update(process_info)
        return result

    def score(self, pe: PERepresentation) -> float:
        """Convenience wrapper returning only the scalar composite fitness score."""
        return float(self.evaluate_properties(pe)["fitness_score"])
