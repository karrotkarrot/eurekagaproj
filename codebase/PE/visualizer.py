"""
PE Visualization & Reporting Module (v2).

Generates:
1. Detailed CSV optimization results & per-generation telemetry logs
2. RDKit 2D molecular grid images of top unique PE candidates
3. GA convergence & diversity/class-composition curves
4. Position-sensitive spatial thermal stress & segment vulnerability profile plots
"""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, List, Tuple

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    from rdkit import Chem
    from rdkit.Chem import Draw
except ImportError:
    Chem = None
    Draw = None

from codebase.PE.representation import PERepresentation


class PEVisualizer:
    """Handles tabular exports, RDKit structure grids, and diagnostic plots for PE v2."""

    @staticmethod
    def create_dataframe(
        scored_population: List[Tuple[PERepresentation, Dict[str, Any]]]
    ) -> Any:
        """Converts scored PE candidates into a Pandas DataFrame (or list of dicts)."""
        rows: List[Dict[str, Any]] = []
        rank = 0
        for pe, props in scored_population:
            if not props.get("valid", False):
                continue
            rank += 1
            rows.append(
                {
                    "Rank": rank,
                    "PE_Class": props.get("pe_class", ""),
                    "Fitness_Score": round(float(props.get("fitness_score", 0.0)), 6),
                    "Thermal_Survival": round(float(props.get("thermal_survival_score", 0.0)), 6),
                    "Processability_Score": round(float(props.get("processability_score", 0.0)), 6),
                    "Mn_Score": round(float(props.get("mn_score", 0.0)), 6),
                    "Degradation_Risk_Index": round(float(props.get("degradation_risk_index", 0.0)), 6),
                    "Mn_g_mol": round(float(props.get("mn", 0.0)), 3),
                    "Total_Carbons": int(props.get("total_carbons", 0)),
                    "Tertiary_Carbons": int(props.get("num_tertiary_carbons", 0)),
                    "Branches_Per_1000C": round(float(props.get("branches_per_1000c", 0.0)), 2),
                    "Active_Units": int(props.get("num_active_units", pe.num_active_units)),
                    "Branched_Units": int(props.get("num_branched_units", pe.num_branched_units)),
                    "Estimated_Tm_C": round(float(props.get("estimated_tm_c", 0.0)), 2),
                    "Estimated_Density_g_cm3": round(float(props.get("estimated_density", 0.0)), 4),
                    "Estimated_Crystallinity_Pct": round(float(props.get("estimated_crystallinity", 0.0)), 2),
                    "Active_Segment_Layout": props.get("active_layout", pe.active_layout_summary()),
                    "Full_10Slot_Layout": props.get("full_layout", pe.layout_summary()),
                    "Canonical_SMILES": props.get("canonical_smiles", ""),
                    "SELFIES": pe.to_selfies(),
                }
            )
        if pd is not None:
            return pd.DataFrame(rows)
        return rows

    @staticmethod
    def save_dataframe_csv(df_or_rows: Any, filepath: str) -> None:
        """Exports a DataFrame or list of dicts to CSV."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        if pd is not None and isinstance(df_or_rows, pd.DataFrame):
            df_or_rows.to_csv(filepath, index=False)
        elif isinstance(df_or_rows, list) and len(df_or_rows) > 0:
            keys = list(df_or_rows[0].keys())
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(df_or_rows)

    @staticmethod
    def save_history_csv(history: List[Dict[str, Any]], filepath: str) -> None:
        """Exports per-generation GA telemetry to CSV."""
        if not history:
            return
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        if pd is not None:
            pd.DataFrame(history).to_csv(filepath, index=False)
        else:
            keys = list(history[0].keys())
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(history)

    @staticmethod
    def draw_top_molecules(
        scored_population: List[Tuple[PERepresentation, Dict[str, Any]]],
        output_image_path: str,
        top_k: int = 6,
    ) -> bool:
        """Generates a 2D RDKit grid image of the top-K unique PE structures."""
        if Chem is None or Draw is None:
            print("[Warning] RDKit is not installed; molecular grid image skipped.")
            return False

        mols = []
        legends = []
        seen_keys = set()

        for pe, props in scored_population:
            if not props.get("valid", False):
                continue
            smiles = props.get("canonical_smiles", "")
            key = (smiles, pe.genotype_signature())
            if key in seen_keys:
                continue
            seen_keys.add(key)

            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                rank = len(mols) + 1
                mols.append(mol)
                legend = (
                    f"#{rank} [{props.get('pe_class', '')}] Fit: {props.get('fitness_score', 0):.3f}\n"
                    f"Therm: {props.get('thermal_survival_score', 0):.3f} | Proc: {props.get('processability_score', 0):.3f}\n"
                    f"Mn: {props.get('mn', 0):.0f} | Tm: {props.get('estimated_tm_c', 0):.1f}C | 3C: {props.get('num_tertiary_carbons', 0)}"
                )
                legends.append(legend)
            if len(mols) >= top_k:
                break

        if not mols:
            return False

        try:
            os.makedirs(os.path.dirname(os.path.abspath(output_image_path)), exist_ok=True)
            img = Draw.MolsToGridImage(
                mols,
                molsPerRow=min(3, len(mols)),
                subImgSize=(420, 340),
                legends=legends,
            )
            img.save(output_image_path)
            return True
        except Exception as exc:
            print(f"[Warning] Failed to save RDKit grid image: {exc}")
            return False

    @staticmethod
    def plot_convergence_and_diversity(
        history: List[Dict[str, Any]],
        output_image_path: str,
    ) -> bool:
        """Plots fitness convergence and population diversity / PE class evolution."""
        if plt is None or not history:
            return False

        gens = [row["generation"] for row in history]
        best_fit = [row["best_fitness"] for row in history]
        mean_fit = [row["mean_fitness"] for row in history]
        best_therm = [row["best_thermal"] for row in history]
        best_proc = [row["best_processability"] for row in history]
        diversity = [row["diversity_ratio"] for row in history]
        hdpe = [row["hdpe_count"] for row in history]
        lldpe = [row["lldpe_count"] for row in history]
        ldpe = [row["ldpe_count"] for row in history]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        # Panel 1: Fitness & Sub-objectives
        ax1.plot(gens, best_fit, label="Best Composite Fitness", color="#1b4f72", linewidth=2.4)
        ax1.plot(gens, mean_fit, label="Population Mean Fitness", color="#5dade2", linewidth=1.8, linestyle="--")
        ax1.plot(gens, best_therm, label="Best Thermal Survival (S_thermal)", color="#c0392b", linewidth=1.5, alpha=0.85)
        ax1.plot(gens, best_proc, label="Best Processability (S_process)", color="#27ae60", linewidth=1.5, alpha=0.85)
        ax1.set_title("GA v2 Fitness & Multi-Objective Evolution")
        ax1.set_xlabel("Generation")
        ax1.set_ylabel("Score (0 - 1)")
        ax1.set_ylim(0.0, 1.05)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="lower right", fontsize=8.5)

        # Panel 2: Diversity Ratio & PE Class Composition
        ax2.stackplot(
            gens,
            lldpe,
            ldpe,
            hdpe,
            labels=["LLDPE (Controlled SCB)", "LDPE (Heavy/LCB)", "HDPE (Linear)"],
            colors=["#2ecc71", "#f39c12", "#95a5a6"],
            alpha=0.55,
        )
        ax2.set_title("Population Diversity & PE Class Composition")
        ax2.set_xlabel("Generation")
        ax2.set_ylabel("Individuals per Class")
        ax2.grid(True, alpha=0.25)

        ax2_twin = ax2.twinx()
        ax2_twin.plot(
            gens,
            diversity,
            color="#8e44ad",
            linewidth=2.2,
            marker="o",
            markersize=3.5,
            label="Unique Phenotype Diversity Ratio",
        )
        ax2_twin.set_ylabel("Unique Diversity Ratio (0 - 1)", color="#8e44ad")
        ax2_twin.set_ylim(0.0, 1.08)

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8.5)

        plt.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(output_image_path)), exist_ok=True)
        fig.savefig(output_image_path, dpi=180)
        plt.close(fig)
        return True

    @staticmethod
    def plot_spatial_stress_profile(
        pe: PERepresentation,
        props: Dict[str, Any],
        output_image_path: str,
    ) -> bool:
        """Visualizes spatial thermal stress, segment risk, and unit topology of a polymer."""
        if plt is None or not props.get("valid", False):
            return False

        active = pe.active_segments
        stress = props.get("segment_stress", [])
        end_stress = props.get("end_stress", [])
        core_stress = props.get("core_stress", [])
        scission_risk = props.get("segment_scission_risk", [])
        survival = props.get("segment_survival", [])
        if not active or len(stress) != len(active):
            return False

        x = list(range(1, len(active) + 1))
        labels = [f"U{i}\n{seg.short_code()}" for i, seg in enumerate(active, start=1)]
        bar_colors = []
        for seg in active:
            if not seg.is_branched:
                bar_colors.append("#3498db")
            elif seg.branch_length >= 8:
                bar_colors.append("#c0392b")
            elif seg.bend_direction == "left":
                bar_colors.append("#27ae60")
            elif seg.bend_direction == "right":
                bar_colors.append("#16a085")
            else:
                bar_colors.append("#f39c12")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)

        # Top panel: Spatial thermal stress curves
        ax1.plot(x, stress, marker="o", color="#d35400", linewidth=2.4, label="Composite Spatial Stress H(i)")
        ax1.plot(
            x,
            [1.0 + 0.45 * v for v in end_stress],
            linestyle="--",
            color="#e67e22",
            alpha=0.75,
            label="End-Friction Component",
        )
        ax1.plot(
            x,
            [1.0 + 0.55 * v for v in core_stress],
            linestyle=":",
            color="#c0392b",
            alpha=0.80,
            label="Core Shear Hotspot Component",
        )
        ax1.set_title(
            f"Top Candidate Spatial Thermal Stress Profile [{props.get('pe_class', '')}] "
            f"(Fit={props.get('fitness_score', 0):.3f}, S_thermal={props.get('thermal_survival_score', 0):.3f}, "
            f"S_process={props.get('processability_score', 0):.3f})"
        )
        ax1.set_ylabel("Relative Stress Factor H(i)")
        ax1.set_ylim(0.95, max(stress) + 0.22)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=True)

        # Bottom panel: Segment scission risk vs survival bar chart
        bars = ax2.bar(x, scission_risk, color=bar_colors, alpha=0.85, width=0.58, label="Segment Scission Risk p(i)")
        for bar, risk_val, surv_val in zip(bars, scission_risk, survival):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                risk_val + 0.005,
                f"p={risk_val:.2f}\nS={surv_val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax2.set_ylabel("Local Scission Risk p(i)")
        ax2.set_xlabel("Active Polymer Segment Position & Genotype Code (Blue=Linear, Green/Teal=SCB L/R, Orange=SCB S, Red=LCB)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=8.5)
        ax2.set_ylim(0.0, max(0.25, max(scission_risk) * 1.35))
        ax2.grid(True, axis="y", alpha=0.3)

        plt.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(output_image_path)), exist_ok=True)
        fig.savefig(output_image_path, dpi=180)
        plt.close(fig)
        return True
