"""
Main CLI Runner for Polyethylene (PE) Genetic Algorithm Optimization (v2).

Runs the v2 10-unit modular GA with Indexed Multiset-Safe PMX, Hybrid Scramble +
Creep Mutation, Canonical-Deduplicated Linear Rank Selection (s=1.5), 1-Elite
Anchor + Hall-of-Fame, and Simplified Position-Sensitive Thermal + Processability
Fitness Evaluation.

Outputs are saved to `output_pe_v2/` by default so v1 results in `output_pe/`
remain preserved for comparative analysis.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

# Ensure workspace root is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from codebase.PE.fitness import PEFitnessEvaluator
from codebase.PE.ga_generator import PEGAGenerator, ScoredIndividual
from codebase.PE.visualizer import PEVisualizer


DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_pe_v2")


def run_pe_optimization_v2(
    generations: int = 30,
    pop_size: int = 40,
    target_mn: float = 1000.0,
    selection_pressure: float = 1.5,
    crossover_rate: float = 0.85,
    mutation_rate: float = 0.40,
    creep_rate: float = 0.35,
    seed: Optional[int] = 42,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Runs the v2 PE Genetic Algorithm optimization loop and exports reports."""
    if verbose:
        print("=" * 84)
        print("Polyethylene (PE) Genetic Algorithm Optimization v2")
        print(
            f"Generations: {generations} | Pop: {pop_size} | Target Mn: {target_mn:.0f} g/mol | "
            f"Rank s={selection_pressure} | Seed={seed}"
        )
        print("=" * 84)

    evaluator = PEFitnessEvaluator(target_mn=target_mn)
    ga = PEGAGenerator(
        population_size=pop_size,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        creep_rate=creep_rate,
        selection_pressure=selection_pressure,
        elite_count=1,
        hall_of_fame_size=max(10, pop_size),
        evaluator=evaluator,
        seed=seed,
    )

    population = ga.initialize_population()
    scored_pop: List[ScoredIndividual] = []

    for gen in range(1, generations + 1):
        population, scored_pop = ga.step_generation(population, generation=gen)
        stats = ga.history[-1]
        if verbose:
            print(
                f"[Gen {gen:02d}/{generations:02d}] "
                f"Best: {stats['best_fitness']:.4f} (Mean: {stats['mean_fitness']:.4f}) | "
                f"Therm: {stats['best_thermal']:.3f} | Proc: {stats['best_processability']:.3f} | "
                f"Mn: {stats['best_mn']:.1f} | Tm: {stats['best_tm_c']:.1f}C | "
                f"Class: {stats['best_pe_class']:<5s} | "
                f"Div: {stats['diversity_ratio']:.2f} "
                f"(LLDPE:{stats['lldpe_count']} LDPE:{stats['ldpe_count']} HDPE:{stats['hdpe_count']})"
            )

    # Final evaluation of the latest population & merge with Hall-of-Fame
    final_scored = ga.evaluate_population(population)
    ga.hall_of_fame.update(final_scored)
    hof_top = ga.hall_of_fame.top()

    best_pe, best_props = hof_top[0]

    if verbose:
        print("=" * 84)
        print("Optimization v2 Complete!")
        print(f"Top PE Class      : {best_props['pe_class']}")
        print(f"Composite Fitness : {best_props['fitness_score']:.4f}")
        print(
            f"  S_thermal       : {best_props['thermal_survival_score']:.4f} "
            f"(Deg Risk: {best_props['degradation_risk_index']:.4f})"
        )
        print(
            f"  S_process       : {best_props['processability_score']:.4f} "
            f"(Tm: {best_props['estimated_tm_c']:.1f}°C, Density: {best_props['estimated_density']:.4f} g/cm³, "
            f"Cryst: {best_props['estimated_crystallinity']:.1f}%)"
        )
        print(
            f"  S_Mn            : {best_props['mn_score']:.4f} "
            f"(Mn: {best_props['mn']:.1f} g/mol, Carbons: {best_props['total_carbons']}, "
            f"Tertiary: {best_props['num_tertiary_carbons']})"
        )
        print(f"Active Layout     : {best_props['active_layout']}")
        print(f"Canonical SMILES  : {best_props['canonical_smiles']}")
        print("=" * 84)

    os.makedirs(output_dir, exist_ok=True)
    results_csv = os.path.join(output_dir, "pe_v2_optimization_results.csv")
    history_csv = os.path.join(output_dir, "pe_v2_generation_history.csv")
    grid_img = os.path.join(output_dir, "top_pe_v2_candidates.png")
    conv_img = os.path.join(output_dir, "ga_v2_convergence_diversity.png")
    stress_img = os.path.join(output_dir, "spatial_thermal_stress_profile.png")

    df = PEVisualizer.create_dataframe(hof_top)
    PEVisualizer.save_dataframe_csv(df, results_csv)
    PEVisualizer.save_history_csv(ga.history, history_csv)
    grid_ok = PEVisualizer.draw_top_molecules(hof_top, grid_img, top_k=6)
    conv_ok = PEVisualizer.plot_convergence_and_diversity(ga.history, conv_img)
    stress_ok = PEVisualizer.plot_spatial_stress_profile(best_pe, best_props, stress_img)

    if verbose:
        print(f"Saved Hall-of-Fame CSV       : {results_csv}")
        print(f"Saved Generation History CSV : {history_csv}")
        if grid_ok:
            print(f"Saved RDKit Candidate Grid   : {grid_img}")
        if conv_ok:
            print(f"Saved Convergence/Div Plot   : {conv_img}")
        if stress_ok:
            print(f"Saved Spatial Stress Profile : {stress_img}")
        print("=" * 84)

    return {
        "best_pe": best_pe,
        "best_props": best_props,
        "hall_of_fame": hof_top,
        "history": ga.history,
        "outputs": {
            "results_csv": results_csv,
            "history_csv": history_csv,
            "grid_img": grid_img if grid_ok else None,
            "conv_img": conv_img if conv_ok else None,
            "stress_img": stress_img if stress_ok else None,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Polyethylene (PE) Genetic Algorithm v2 Optimization Runner"
    )
    parser.add_argument("--generations", type=int, default=30, help="Number of GA generations")
    parser.add_argument("--pop_size", type=int, default=40, help="Population size per generation")
    parser.add_argument("--target_mn", type=float, default=1000.0, help="Target Mn window center (g/mol)")
    parser.add_argument("--selection_pressure", type=float, default=1.5, help="Linear Rank selection pressure s in [1, 2]")
    parser.add_argument("--crossover_rate", type=float, default=0.85, help="Indexed Multiset PMX crossover probability")
    parser.add_argument("--mutation_rate", type=float, default=0.40, help="Hybrid Scramble + Creep mutation probability")
    parser.add_argument("--creep_rate", type=float, default=0.35, help="Per-unit Stage B parameter creep probability")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for v2 reports (preserves v1 output_pe/ by default)",
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    run_pe_optimization_v2(
        generations=args.generations,
        pop_size=args.pop_size,
        target_mn=args.target_mn,
        selection_pressure=args.selection_pressure,
        crossover_rate=args.crossover_rate,
        mutation_rate=args.mutation_rate,
        creep_rate=args.creep_rate,
        seed=args.seed,
        output_dir=args.output_dir,
    )
