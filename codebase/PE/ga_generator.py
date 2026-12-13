"""
PE Genetic Algorithm Generator Module (v2).

Resolves the four operator mismatches identified between v1 and Katoch et al. (2021):
1. Indexed Multiset-Safe PMX Crossover (occurrence tagging + visited cycle breaker)
   to safely recombine chromosomes containing duplicate PESegment blocks.
2. Two-Stage Hybrid Scramble + Intra-Unit Creep Mutation (Stage A topological slice
   shuffle + Stage B parameter creep) to prevent allelic freeze.
3. Canonical-Deduplicated Linear Rank Selection (selection pressure s=1.5) to block
   identical clones from dominating the breeding pool.
4. 1-Elite Anchor (k_elite=1) + Hall-of-Fame archive to protect top building blocks
   against Scramble fragmentation without v1's greedy 20% elitism collapse.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from codebase.PE.fitness import PEFitnessEvaluator
from codebase.PE.representation import (
    ALLOWED_BACKBONE_CARBONS,
    ALLOWED_BEND_DIRECTIONS,
    ALLOWED_BRANCH_LENGTHS,
    MAX_UNITS,
    MIN_ACTIVE_UNITS,
    PERepresentation,
    PESegment,
)

TaggedGene = Tuple[PESegment, int]
ScoredIndividual = Tuple[PERepresentation, Dict[str, Any]]


def _phenotype_key(pe: PERepresentation, props: Dict[str, Any]) -> Tuple[str, Tuple[PESegment, ...]]:
    """Unique identity combining Canonical Isomeric SMILES and expressed genotype sequence."""
    return (props.get("canonical_smiles", ""), pe.genotype_signature())


class HallOfFame:
    """Archives the top K unique polymer structures discovered across all generations."""

    def __init__(self, max_size: int = 10):
        self.max_size = max(1, max_size)
        self._entries: Dict[Tuple[str, Tuple[PESegment, ...]], ScoredIndividual] = {}

    def update(self, scored_population: List[ScoredIndividual]) -> None:
        for pe, props in scored_population:
            if not props.get("valid", False):
                continue
            key = _phenotype_key(pe, props)
            existing = self._entries.get(key)
            if existing is None or props["fitness_score"] > existing[1]["fitness_score"]:
                self._entries[key] = (pe.clone(), dict(props))

        # Keep only top max_size entries
        if len(self._entries) > self.max_size:
            ranked = sorted(
                self._entries.items(),
                key=lambda kv: kv[1][1]["fitness_score"],
                reverse=True,
            )[: self.max_size]
            self._entries = dict(ranked)

    def top(self, k: Optional[int] = None) -> List[ScoredIndividual]:
        ranked = sorted(
            self._entries.values(),
            key=lambda item: item[1]["fitness_score"],
            reverse=True,
        )
        return ranked[:k] if k is not None else ranked

    def __len__(self) -> int:
        return len(self._entries)


class PEGAGenerator:
    """v2 Genetic Algorithm optimizer operating on 10-unit PERepresentation chromosomes."""

    def __init__(
        self,
        population_size: int = 40,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.40,
        creep_rate: float = 0.35,
        selection_pressure: float = 1.5,
        elite_count: int = 1,
        hall_of_fame_size: int = 10,
        evaluator: Optional[PEFitnessEvaluator] = None,
        seed: Optional[int] = None,
    ):
        if not (1.0 <= selection_pressure <= 2.0):
            raise ValueError(f"selection_pressure s must be in [1.0, 2.0], got {selection_pressure}")

        self.pop_size = max(4, int(population_size))
        self.crossover_rate = float(crossover_rate)
        self.mutation_rate = float(mutation_rate)
        self.creep_rate = float(creep_rate)
        self.selection_pressure = float(selection_pressure)
        self.elite_count = max(1, int(elite_count))
        self.evaluator = evaluator if evaluator is not None else PEFitnessEvaluator()
        self.rng = random.Random(seed)

        self.evaluated_cache: Dict[Tuple[PESegment, ...], Dict[str, Any]] = {}
        self.hall_of_fame = HallOfFame(max_size=hall_of_fame_size)
        self.history: List[Dict[str, Any]] = []

    def initialize_population(self) -> List[PERepresentation]:
        """Generates a diverse initial population covering linear, SCB, and branched topologies."""
        population: List[PERepresentation] = []
        for idx in range(self.pop_size):
            # Vary branching probability across initial seeds so HDPE, LLDPE, and LDPE are all sampled
            branch_prob = 0.15 + 0.55 * (idx / max(1, self.pop_size - 1))
            active_prob = self.rng.uniform(0.60, 0.95)
            population.append(
                PERepresentation.random(
                    rng=self.rng,
                    active_prob=active_prob,
                    branch_prob=branch_prob,
                )
            )
        return population

    def evaluate_population(self, population: List[PERepresentation]) -> List[ScoredIndividual]:
        """Evaluates every individual with exact genotype-signature caching, sorted best-first."""
        scored_pop: List[ScoredIndividual] = []
        for pe in population:
            sig = pe.genotype_signature()
            props = self.evaluated_cache.get(sig)
            if props is None:
                props = self.evaluator.evaluate_properties(pe)
                self.evaluated_cache[sig] = props
            scored_pop.append((pe, props))

        scored_pop.sort(key=lambda item: item[1]["fitness_score"], reverse=True)
        return scored_pop

    @staticmethod
    def deduplicate_scored(scored_pop: List[ScoredIndividual]) -> List[ScoredIndividual]:
        """Removes duplicate phenotypes (Canonical Isomeric SMILES + active genotype), keeping best."""
        seen: Dict[Tuple[str, Tuple[PESegment, ...]], ScoredIndividual] = {}
        for pe, props in scored_pop:
            key = _phenotype_key(pe, props)
            if key not in seen or props["fitness_score"] > seen[key][1]["fitness_score"]:
                seen[key] = (pe, props)
        return list(seen.values())

    @staticmethod
    def linear_rank_probabilities(m: int, s: float = 1.5) -> List[float]:
        """
        Computes Linear Rank Selection probabilities for M individuals sorted
        from worst (r=1) to best (r=M):
            P(r) = (2 - s) / M + 2 * (r - 1) * (s - 1) / (M * (M - 1))
        """
        if m <= 0:
            return []
        if m == 1:
            return [1.0]
        return [
            ((2.0 - s) / m) + (2.0 * (r - 1) * (s - 1.0)) / (m * (m - 1))
            for r in range(1, m + 1)
        ]

    def select_parents_rank(self, scored_pop: List[ScoredIndividual]) -> Tuple[PERepresentation, PERepresentation]:
        """
        Canonical-Deduplicated Linear Rank Selection (s=1.5).
        Deduplicates clones before assigning linear ranks so duplicate phenotypes
        cannot hijack the breeding pool.
        """
        unique_pop = self.deduplicate_scored(scored_pop)
        # Sort ascending: index 0 is worst (r=1), index M-1 is best (r=M)
        unique_pop.sort(key=lambda item: item[1]["fitness_score"])
        m = len(unique_pop)
        probs = self.linear_rank_probabilities(m, self.selection_pressure)

        if m == 1:
            p = unique_pop[0][0]
            return p.clone(), p.clone()

        indices = list(range(m))
        idx1 = self.rng.choices(indices, weights=probs, k=1)[0]

        # Sample second parent without self-mating
        rem_indices = [i for i in indices if i != idx1]
        rem_weights = [probs[i] for i in rem_indices]
        idx2 = self.rng.choices(rem_indices, weights=rem_weights, k=1)[0]

        return unique_pop[idx1][0].clone(), unique_pop[idx2][0].clone()

    @staticmethod
    def _tag_occurrences(segments: List[PESegment]) -> List[TaggedGene]:
        """Tags each PESegment with its within-parent occurrence index to guarantee uniqueness."""
        counts: Dict[PESegment, int] = {}
        tagged: List[TaggedGene] = []
        for seg in segments:
            occ = counts.get(seg, 0)
            tagged.append((seg, occ))
            counts[seg] = occ + 1
        return tagged

    def crossover_pmx(
        self,
        parent1: PERepresentation,
        parent2: PERepresentation,
        cut_points: Optional[Tuple[int, int]] = None,
    ) -> Tuple[PERepresentation, PERepresentation]:
        """
        Indexed Multiset-Safe Partially Mapped Crossover (PMX) on 10-slot chromosomes.

        1. Tags duplicate PESegment units with occurrence counters (TaggedGene).
        2. Swaps a two-point window [c1, c2) between parents.
        3. Resolves exterior slots via partial mapping tables guarded by a `visited`
           cycle-breaker set, guaranteeing termination with zero infinite loops.
        """
        p1_tagged = self._tag_occurrences(parent1.segments)
        p2_tagged = self._tag_occurrences(parent2.segments)

        if cut_points is not None:
            c1, c2 = cut_points
        else:
            c1 = self.rng.randint(0, MAX_UNITS - 2)
            c2 = self.rng.randint(c1 + 1, MAX_UNITS - 1)
            if c1 == 0 and c2 == MAX_UNITS:
                c2 = MAX_UNITS - 1

        map_2_to_1: Dict[TaggedGene, TaggedGene] = {
            p2_tagged[k]: p1_tagged[k] for k in range(c1, c2)
        }
        map_1_to_2: Dict[TaggedGene, TaggedGene] = {
            p1_tagged[k]: p2_tagged[k] for k in range(c1, c2)
        }
        child1_window_set = set(p2_tagged[c1:c2])
        child2_window_set = set(p1_tagged[c1:c2])

        child1_segs: List[Optional[PESegment]] = [None] * MAX_UNITS
        child2_segs: List[Optional[PESegment]] = [None] * MAX_UNITS

        for k in range(c1, c2):
            child1_segs[k] = p2_tagged[k][0]
            child2_segs[k] = p1_tagged[k][0]

        for i in range(MAX_UNITS):
            if c1 <= i < c2:
                continue

            # Resolve Child 1 exterior slot i
            cand1 = p1_tagged[i]
            visited1 = {cand1}
            while cand1 in child1_window_set and cand1 in map_2_to_1:
                nxt = map_2_to_1[cand1]
                if nxt in visited1:
                    break
                visited1.add(nxt)
                cand1 = nxt
            child1_segs[i] = cand1[0]

            # Resolve Child 2 exterior slot i
            cand2 = p2_tagged[i]
            visited2 = {cand2}
            while cand2 in child2_window_set and cand2 in map_1_to_2:
                nxt = map_1_to_2[cand2]
                if nxt in visited2:
                    break
                visited2.add(nxt)
                cand2 = nxt
            child2_segs[i] = cand2[0]

        return (
            PERepresentation([seg for seg in child1_segs if seg is not None]),
            PERepresentation([seg for seg in child2_segs if seg is not None]),
        )

    def _creep_segment(self, seg: PESegment, can_deactivate: bool) -> PESegment:
        """Applies one incremental local parameter mutation to a single PESegment."""
        choices = ["backbone_carbons", "branch_length"]
        if seg.branch_length > 0:
            choices.append("bend_direction")
        if (not seg.active) or can_deactivate:
            choices.append("active")

        field = self.rng.choice(choices)

        active = seg.active
        backbone = seg.backbone_carbons
        branch = seg.branch_length
        bend = seg.bend_direction

        if field == "backbone_carbons":
            idx = (
                ALLOWED_BACKBONE_CARBONS.index(backbone)
                if backbone in ALLOWED_BACKBONE_CARBONS
                else 2
            )
            step = self.rng.choice([-1, 1])
            new_idx = max(0, min(len(ALLOWED_BACKBONE_CARBONS) - 1, idx + step))
            if new_idx == idx:
                new_idx = idx - step
            backbone = ALLOWED_BACKBONE_CARBONS[new_idx]

        elif field == "branch_length":
            idx = (
                ALLOWED_BRANCH_LENGTHS.index(branch)
                if branch in ALLOWED_BRANCH_LENGTHS
                else 0
            )
            step = self.rng.choice([-1, 1])
            new_idx = max(0, min(len(ALLOWED_BRANCH_LENGTHS) - 1, idx + step))
            if new_idx == idx:
                new_idx = idx - step
            branch = ALLOWED_BRANCH_LENGTHS[new_idx]
            if branch == 0:
                bend = "straight"
            elif seg.branch_length == 0:
                bend = self.rng.choice(ALLOWED_BEND_DIRECTIONS)  # type: ignore[assignment]

        elif field == "bend_direction":
            other_bends = [b for b in ALLOWED_BEND_DIRECTIONS if b != bend]
            bend = self.rng.choice(other_bends)  # type: ignore[assignment]

        elif field == "active":
            active = not active

        return PESegment(
            active=active,
            backbone_carbons=backbone,
            branch_length=branch,
            bend_direction=bend,
        )

    def mutate_scramble_hybrid(self, individual: PERepresentation) -> PERepresentation:
        """
        Two-Stage Hybrid Scramble + Intra-Unit Parameter Creep Mutation:
        - Stage A (Topological Scramble): Shuffles a random slice [i:j] (2 <= j-i <= 6)
          to explore branch spacing and clustering layouts.
        - Stage B (Parameter Creep): Independently perturbs unit parameters inside
          [i:j] with probability `creep_rate` (default 0.35), preventing allelic freeze
          even when all units in the slice are identical.
        """
        segs = list(individual.segments)
        win_len = self.rng.randint(2, 6)
        i = self.rng.randint(0, MAX_UNITS - win_len)
        j = i + win_len

        # Stage A: Topological Scramble
        original_window = segs[i:j]
        window_was_uniform = len(set(original_window)) <= 1
        scrambled = list(original_window)
        if not window_was_uniform:
            for _ in range(5):
                self.rng.shuffle(scrambled)
                if scrambled != original_window:
                    break
        segs[i:j] = scrambled

        # Stage B: Intra-Unit Parameter Creep
        mutated_any = False
        for idx in range(i, j):
            if self.rng.random() < self.creep_rate:
                active_count = sum(1 for s in segs if s.active)
                can_deactivate = active_count > MIN_ACTIVE_UNITS
                segs[idx] = self._creep_segment(segs[idx], can_deactivate=can_deactivate)
                mutated_any = True

        # Prevent no-op allelic freeze when the scrambled window was uniform
        if window_was_uniform and not mutated_any:
            target_idx = self.rng.randrange(i, j)
            active_count = sum(1 for s in segs if s.active)
            can_deactivate = active_count > MIN_ACTIVE_UNITS
            segs[target_idx] = self._creep_segment(segs[target_idx], can_deactivate=can_deactivate)

        return PERepresentation(segs)

    def step_generation(
        self,
        population: List[PERepresentation],
        generation: Optional[int] = None,
    ) -> Tuple[List[PERepresentation], List[ScoredIndividual]]:
        """Advances the GA by 1 generation and logs population diversity/fitness statistics."""
        scored_pop = self.evaluate_population(population)
        self.hall_of_fame.update(scored_pop)

        # Record generation telemetry
        gen_num = generation if generation is not None else len(self.history) + 1
        fitness_vals = [props["fitness_score"] for _, props in scored_pop]
        unique_pop = self.deduplicate_scored(scored_pop)
        class_counts = {"HDPE": 0, "LLDPE": 0, "LDPE": 0}
        for _, props in scored_pop:
            cls_name = props.get("pe_class", "")
            if cls_name in class_counts:
                class_counts[cls_name] += 1

        top_props = scored_pop[0][1]
        self.history.append(
            {
                "generation": gen_num,
                "best_fitness": float(fitness_vals[0]),
                "mean_fitness": float(sum(fitness_vals) / len(fitness_vals)),
                "best_thermal": float(top_props.get("thermal_survival_score", 0.0)),
                "best_processability": float(top_props.get("processability_score", 0.0)),
                "best_mn": float(top_props.get("mn", 0.0)),
                "best_tm_c": float(top_props.get("estimated_tm_c", 0.0)),
                "best_pe_class": top_props.get("pe_class", "UNKNOWN"),
                "unique_count": len(unique_pop),
                "diversity_ratio": float(len(unique_pop) / len(scored_pop)),
                "hdpe_count": class_counts["HDPE"],
                "lldpe_count": class_counts["LLDPE"],
                "ldpe_count": class_counts["LDPE"],
            }
        )

        # 1-Elite Anchor (k_elite = 1 by default)
        next_gen: List[PERepresentation] = [
            scored_pop[idx][0].clone()
            for idx in range(min(self.elite_count, len(scored_pop)))
        ]

        while len(next_gen) < self.pop_size:
            p1, p2 = self.select_parents_rank(scored_pop)

            if self.rng.random() < self.crossover_rate:
                c1, c2 = self.crossover_pmx(p1, p2)
            else:
                c1, c2 = p1.clone(), p2.clone()

            if self.rng.random() < self.mutation_rate:
                c1 = self.mutate_scramble_hybrid(c1)
            if self.rng.random() < self.mutation_rate:
                c2 = self.mutate_scramble_hybrid(c2)

            next_gen.append(c1)
            if len(next_gen) < self.pop_size:
                next_gen.append(c2)

        return next_gen, scored_pop
