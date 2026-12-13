# Polyethylene (PE) Genetic Algorithm Optimization — v2

v2 redesign of the Polyethylene (PE) polymer structure optimization framework, resolving premature convergence to zero-branch linear alkanes observed in v1 (`obsolete` branch).

## Key Architectural Changes (v1 → v2)

| Area | v1 (`obsolete` branch) | v2 (Current) |
| :--- | :--- | :--- |
| **1. Genotype** | Variable-length SMILES/SELFIES string mutation | Fixed 10-slot modular `PESegment` (`frozen=True`) array with `active` flag (min 3 active) |
| **2. Decoding** | Lossy regex back-parsing (`from_smiles()`) | Deterministic midpoint-carbon & stereochemical (`straight`/`left`/`right` → `C`/`[C@H]`/`[C@@H]`) direct compilation |
| **3. Crossover** | Random SELFIES token single-point cut | **Indexed Multiset-Safe PMX** (`TaggedGene` occurrence indexing + `visited` cycle breaker) |
| **4. Mutation** | Single-token SELFIES modify/insert/delete | **Two-Stage Hybrid Mutation** (Stage A: slice topological Scramble + Stage B: intra-unit parameter Creep) |
| **5. Selection** | 20% Elitism + greedy Tournament ($k=3$) | **Canonical-Deduplicated Linear Rank Selection ($s=1.5$)** + **1-Elite Anchor ($k=1$)** & `HallOfFame` |
| **6. Fitness** | Position-blind $M_n$ + global tertiary carbon ratio | **Simplified Position-Sensitive Spatial Thermal Stress** ($S_{\text{thermal}}$) + **Melt Processability/Viscosity Balance** ($S_{\text{process}}$) + **$M_n$ Window** ($S_{M_n}$) + `CFDExtruderHook` |

## Quick Start

```bash
# Run unit tests (using workspace .venv)
.venv/bin/pytest codebase/PE/tests/test_pe_v2.py -v

# Run v2 GA optimization (writes to codebase/PE/output_pe_v2/, preserving v1 output_pe/)
.venv/bin/python codebase/PE/main.py --generations 30 --pop_size 40 --target_mn 1000 --seed 42
```

## Module Layout

- `representation.py` — `PESegment` (immutable unit gene) and `PERepresentation` (10-unit chromosome → deterministic Isomeric SMILES & SELFIES).
- `validator.py` — RDKit sanitization, Isomeric Canonical SMILES, tertiary carbon SMARTS detection (`[CH1]([#6])([#6])[#6]`), and PE class classification (`HDPE`/`LLDPE`/`LDPE`).
- `fitness.py` — Simplified spatial thermal stress + processability/viscosity balance + $M_n$ window + `CFDExtruderHook`.
- `ga_generator.py` — Deduplicated Linear Rank Selection ($s=1.5$), Indexed Multiset-Safe PMX, Two-Stage Hybrid Scramble+Creep Mutation, 1-Elite Anchor, and `HallOfFame`.
- `visualizer.py` — CSV exports, RDKit 2D grid, GA convergence/diversity plot, and spatial thermal stress profile plot.
- `main.py` — CLI runner.
- `tests/test_pe_v2.py` — Comprehensive pytest suite verifying all 6 architectural upgrades.
