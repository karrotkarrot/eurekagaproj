"""
Comprehensive unit & integration tests for Polyethylene (PE) GA v2.

Verifies all 6 core architectural modifications from v1 -> v2:
1. 10-unit fixed-slot immutable PESegment genotype + active flag variable length
2. Lossless midpoint-carbon & stereochemistry (@/@@) SMILES/SELFIES compilation
3. Indexed Multiset-Safe PMX cycle safety (1,000 randomized duplicate-heavy runs)
4. Two-stage Hybrid Scramble + Creep mutation (prevents allelic freeze)
5. Canonical-deduplicated Linear Rank Selection (s=1.5) + 1-elite anchor & Hall-of-Fame
6. Simplified position-sensitive thermal stress + processability/viscosity balance
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from codebase.PE.fitness import CFDExtruderHook, PEFitnessEvaluator
from codebase.PE.ga_generator import PEGAGenerator
from codebase.PE.main import run_pe_optimization_v2
from codebase.PE.representation import MAX_UNITS, MIN_ACTIVE_UNITS, PERepresentation, PESegment
from codebase.PE.validator import PEValidator


class TestGenotypeAndDecoding:
    def test_segment_immutability_and_hashability(self):
        seg = PESegment(active=True, backbone_carbons=4, branch_length=2, bend_direction="left")
        with pytest.raises(FrozenInstanceError):
            seg.branch_length = 4  # type: ignore[misc]

        seg_copy = PESegment(active=True, backbone_carbons=4, branch_length=2, bend_direction="left")
        assert seg == seg_copy
        assert hash(seg) == hash(seg_copy)
        assert len({seg, seg_copy}) == 1

    def test_fixed_10_slot_and_min_active_repair(self):
        with pytest.raises(ValueError):
            PERepresentation([PESegment() for _ in range(8)])

        mostly_inactive = [PESegment(active=(i == 0), backbone_carbons=4) for i in range(MAX_UNITS)]
        pe = PERepresentation(mostly_inactive)
        assert len(pe.segments) == MAX_UNITS
        assert pe.num_active_units >= MIN_ACTIVE_UNITS

    def test_stereochemistry_and_tertiary_carbon_integrity(self):
        # Asymmetric branched chain so RDKit retains @ and @@ stereocenters in Canonical Isomeric SMILES
        segs = [
            PESegment(True, 6, 0, "straight"),
            PESegment(True, 4, 2, "left"),
            PESegment(True, 5, 0, "straight"),
            PESegment(True, 4, 4, "right"),
            PESegment(True, 6, 0, "straight"),
            PESegment(True, 2, 1, "left"),  # 2-carbon branched at last active slot edge case
            PESegment(False, 4, 0, "straight"),
            PESegment(False, 4, 0, "straight"),
            PESegment(False, 4, 0, "straight"),
            PESegment(False, 4, 0, "straight"),
        ]
        pe = PERepresentation(segs)
        smiles = pe.to_smiles()
        assert "[C@H]" in smiles
        assert "[C@@H]" in smiles

        is_valid, canon = PEValidator.validate_and_canonicalize(smiles)
        assert is_valid
        assert canon is not None
        assert "@" in canon

        total_c, num_tert = PEValidator.count_carbons_and_tertiary(canon)
        assert total_c == pe.total_carbons
        assert num_tert == 3

        chain_selfies = pe.to_selfies()
        assert isinstance(chain_selfies, str) and len(chain_selfies) > 0
        seg_selfies = pe.to_segment_selfies()
        assert len(seg_selfies) == pe.num_active_units


class TestIndexedMultisetPMX:
    def test_pmx_cycle_safety_1000_duplicate_runs(self):
        ga = PEGAGenerator(population_size=10, seed=123)
        seg_a = PESegment(True, 4, 0, "straight")
        seg_b = PESegment(True, 4, 2, "left")
        seg_c = PESegment(True, 6, 4, "right")
        seg_off = PESegment(False, 4, 0, "straight")

        # Parents intentionally packed with duplicate segments that would cause cycles in textbook PMX
        p1 = PERepresentation([seg_a, seg_b, seg_a, seg_c, seg_a, seg_b, seg_off, seg_a, seg_c, seg_a])
        p2 = PERepresentation([seg_b, seg_a, seg_c, seg_a, seg_b, seg_a, seg_a, seg_off, seg_a, seg_c])

        for _ in range(1000):
            c1, c2 = ga.crossover_pmx(p1, p2)
            assert len(c1.segments) == MAX_UNITS
            assert len(c2.segments) == MAX_UNITS
            assert c1.num_active_units >= MIN_ACTIVE_UNITS
            assert c2.num_active_units >= MIN_ACTIVE_UNITS

        valid1, _ = PEValidator.validate_representation(c1)
        valid2, _ = PEValidator.validate_representation(c2)
        assert valid1 and valid2

    def test_pmx_identical_parents_no_loop(self):
        ga = PEGAGenerator(population_size=10, seed=7)
        uniform = PERepresentation([PESegment(True, 6, 0, "straight")] * MAX_UNITS)
        c1, c2 = ga.crossover_pmx(uniform, uniform, cut_points=(2, 7))
        assert c1 == uniform
        assert c2 == uniform


class TestHybridScrambleCreepMutation:
    def test_breaks_allelic_freeze_on_uniform_chromosome(self):
        ga = PEGAGenerator(population_size=10, creep_rate=0.35, seed=99)
        uniform = PERepresentation([PESegment(True, 4, 0, "straight")] * MAX_UNITS)

        mutated = ga.mutate_scramble_hybrid(uniform)
        assert mutated != uniform
        assert len(mutated.segments) == MAX_UNITS
        assert mutated.num_active_units >= MIN_ACTIVE_UNITS
        valid, _ = PEValidator.validate_representation(mutated)
        assert valid

    def test_randomized_mutations_always_valid(self):
        ga = PEGAGenerator(population_size=10, creep_rate=0.35, seed=42)
        rng = random.Random(42)
        ind = PERepresentation.random(rng=rng)
        for _ in range(200):
            ind = ga.mutate_scramble_hybrid(ind)
            assert len(ind.segments) == MAX_UNITS
            assert ind.num_active_units >= MIN_ACTIVE_UNITS
            valid, _ = PEValidator.validate_representation(ind)
            assert valid


class TestDeduplicatedLinearRankSelection:
    def test_linear_rank_probability_distribution(self):
        probs = PEGAGenerator.linear_rank_probabilities(m=10, s=1.5)
        assert len(probs) == 10
        assert pytest.approx(sum(probs), rel=1e-9) == 1.0
        assert pytest.approx(probs[0], rel=1e-9) == (2.0 - 1.5) / 10.0
        assert pytest.approx(probs[-1], rel=1e-9) == 1.5 / 10.0
        assert all(probs[i] < probs[i + 1] for i in range(len(probs) - 1))

    def test_deduplication_prevents_clone_hijack(self):
        evaluator = PEFitnessEvaluator(target_mn=1000.0)
        ga = PEGAGenerator(population_size=20, selection_pressure=1.5, seed=11)

        clone_pe = PERepresentation([PESegment(True, 6, 0, "straight")] * MAX_UNITS)
        other_pe = PERepresentation(
            [
                PESegment(True, 6, 0, "straight"),
                PESegment(True, 6, 2, "left"),
                PESegment(True, 6, 0, "straight"),
                PESegment(True, 6, 0, "straight"),
                PESegment(True, 6, 0, "straight"),
                PESegment(True, 6, 0, "straight"),
                PESegment(True, 6, 0, "straight"),
                PESegment(True, 6, 2, "right"),
                PESegment(True, 6, 0, "straight"),
                PESegment(True, 6, 0, "straight"),
            ]
        )

        # 19 clones of clone_pe + 1 copy of other_pe
        pop = [clone_pe.clone() for _ in range(19)] + [other_pe]
        scored = ga.evaluate_population(pop)
        deduped = ga.deduplicate_scored(scored)
        assert len(deduped) == 2

        # With deduplication and distinct-parent sampling, both parents are always distinct
        p1, p2 = ga.select_parents_rank(scored)
        assert p1 != p2

    def test_one_elite_anchor_and_hall_of_fame(self):
        ga = PEGAGenerator(population_size=12, elite_count=1, seed=21)
        pop = ga.initialize_population()
        next_gen, scored = ga.step_generation(pop, generation=1)

        assert len(next_gen) == 12
        assert next_gen[0] == scored[0][0]
        assert len(ga.hall_of_fame) >= 1
        assert ga.hall_of_fame.top(1)[0][1]["fitness_score"] == scored[0][1]["fitness_score"]


class TestPositionSensitiveFitness:
    def test_constitutional_isomer_position_sensitivity(self):
        """
        Two constitutional isomers with IDENTICAL Mn and IDENTICAL number of branches:
        - Isomer A: 3 ethyl branches clustered tightly in the hot core with same bend
        - Isomer B: 3 ethyl branches spaced out with alternating left/right kinks
        Isomer B MUST score significantly higher in thermal survival & composite fitness.
        """
        lin = PESegment(True, 6, 0, "straight")
        br_l = PESegment(True, 6, 2, "left")
        br_r = PESegment(True, 6, 2, "right")

        # Isomer A: clustered at center (indices 4, 5, 6), uniform bend
        isomer_a = PERepresentation([lin, lin, lin, lin, br_l, br_l, br_l, lin, lin, lin])
        # Isomer B: spaced in cooler flank/off-core slots (indices 2, 5, 7 -> Wait: 2, 6, 8 spaced apart), alternating L/R
        isomer_b = PERepresentation([lin, lin, br_l, lin, lin, lin, br_r, lin, br_l, lin])

        evaluator = PEFitnessEvaluator(target_mn=1000.0)
        res_a = evaluator.evaluate_properties(isomer_a)
        res_b = evaluator.evaluate_properties(isomer_b)

        assert res_a["valid"] and res_b["valid"]
        assert pytest.approx(res_a["mn"], rel=1e-6) == res_b["mn"]
        assert res_a["total_carbons"] == res_b["total_carbons"]
        assert res_a["num_tertiary_carbons"] == res_b["num_tertiary_carbons"] == 3

        # Position sensitivity verified!
        assert res_b["thermal_survival_score"] > res_a["thermal_survival_score"] + 0.10
        assert res_b["fitness_score"] > res_a["fitness_score"] + 0.05

    def test_lldpe_beats_linear_hdpe_collapse(self):
        """Controlled spaced SCB LLDPE beats zero-branch linear HDPE of similar Mn."""
        evaluator = PEFitnessEvaluator(target_mn=1000.0)

        # Pure linear HDPE (~80 carbons, Mn ~1124)
        hdpe = PERepresentation([PESegment(True, 8, 0, "straight")] * MAX_UNITS)

        # Controlled alternating SCB LLDPE (~78 carbons, 3 short branches, Mn ~1096)
        lin8 = PESegment(True, 8, 0, "straight")
        lin6 = PESegment(True, 6, 0, "straight")
        scb_l = PESegment(True, 6, 2, "left")
        scb_r = PESegment(True, 6, 2, "right")
        lldpe = PERepresentation([lin8, lin8, scb_l, lin8, lin6, lin8, scb_r, lin8, scb_l, lin8])

        res_hdpe = evaluator.evaluate_properties(hdpe)
        res_lldpe = evaluator.evaluate_properties(lldpe)

        assert res_hdpe["pe_class"] == "HDPE"
        assert res_lldpe["pe_class"] == "LLDPE"
        assert res_lldpe["processability_score"] > res_hdpe["processability_score"] + 0.35
        assert res_lldpe["fitness_score"] > res_hdpe["fitness_score"] + 0.05

    def test_pluggable_cfd_extruder_hook(self):
        class MockCFDHook(CFDExtruderHook):
            def __init__(self, val: float):
                self.val = val

            def evaluate_extrusion_retention(self, pe: PERepresentation):
                return self.val

        pe = PERepresentation([PESegment(True, 6, 0, "straight")] * MAX_UNITS)
        ev_high = PEFitnessEvaluator(w_cfd=0.25, cfd_hook=MockCFDHook(0.95))
        ev_low = PEFitnessEvaluator(w_cfd=0.25, cfd_hook=MockCFDHook(0.10))

        assert ev_high.score(pe) > ev_low.score(pe) + 0.10


class TestEndToEndRunner:
    def test_cli_runner_exports_all_artifacts(self, tmp_path):
        out_dir = str(tmp_path / "out_v2")
        res = run_pe_optimization_v2(
            generations=5,
            pop_size=12,
            target_mn=1000.0,
            seed=42,
            output_dir=out_dir,
            verbose=False,
        )
        assert res["best_props"]["valid"] is True
        assert len(res["history"]) == 5
        for key in ("results_csv", "history_csv", "grid_img", "conv_img", "stress_img"):
            path = res["outputs"][key]
            assert path is not None and os.path.isfile(path)
            assert os.path.getsize(path) > 0
