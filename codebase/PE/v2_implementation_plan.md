# Polyethylene (PE) Genetic Algorithm v2 Implementation Plan (Phase 2A)

> [!IMPORTANT]
> **Scope of Phase 2A**: This plan specifies the complete redesign of the Polyethylene Genetic Algorithm (GA) optimization system—covering **10-Unit Segment Encoding**, **GA Operator Mismatch Resolution (Rank Selection, Adapted PMX, Hybrid Scramble-Perturb Mutation)**, and **Non-Uniform Heating + Processability Fitness Evaluation**—while providing a clean plug-in interface for **Phase 2B (CFD-kMC Extruder Simulation)**.

---

## 1. Root-Cause Diagnosis: Why v1 Converged Prematurely (1차 시뮬레이션의 한계 및 원인 분석)

In the v1 implementation (`obsolete` branch), the GA consistently collapsed onto a trivial, one-dimensional conclusion (maximizing backbone length $DP$ while driving branch count to zero). Three structural defects caused this premature convergence:

| Defect Area | v1 Behavior (`obsolete` branch) | Consequence / Failure Mode | v2 Resolution |
| :--- | :--- | :--- | :--- |
| **1. Representation & Decoding Loss** | Mutated raw SELFIES strings and reconstructed `PERepresentation` via a naive regex (`r'\(C+?\)'` in `from_smiles()`). | Exact branch positions (`position`) and stereochemical bending directions (`left`/`right` via `@`/`@@`) were destroyed every generation. | **Fixed 10-Unit Segment Array Genotype** that deterministically compiles to SMILES & SELFIES without lossy regex back-parsing. |
| **2. Position-Blind Fitness Function** | Counted only global molecular weight ($M_n$) and total tertiary carbons ($N_{\text{tert}} / N_C$). | Moving a branch from Carbon 2 to Carbon 20 or clustering branches together produced the **exact same score**. Sequence-reordering operators had zero fitness impact. | **Segment-Resolved Non-Uniform Heating Simulation** + local steric/clustering interactions across the 10 units. |
| **3. Greedy Selection & Unchecked Viscosity** | 20% deterministic Elitism + $k=3$ Tournament Selection; no penalty for melt viscosity ($\eta_0 \propto M_w^{3.4}$). | Clones of the highest-$M_n$ linear chain rapidly dominated the population, ignoring real-world recycling processability. | **Canonical-Deduplicated Linear Rank Selection** + **Melt Processability Proxy** alongside thermal survival. |

---

## 2. Genotype–Phenotype Encoding Architecture (10-단위체 기반 유전자 인코딩 및 표현형 매핑)

### 2.1 Overview of the Dual-Layer Representation
To reflect the team's design decision (*"전체 사슬 길이를 최대 10단위 등으로 고정한 후 각 단위체의 평균적인 성질을 유전 알고리즘이 연산하도록 한다"*), we separate the **Biological Layer (Genotype)** from the **Chemical Layer (Phenotype)**:

```mermaid
flowchart LR
    subgraph Genotype ["Genotype (GA Operations Layer)"]
        U1["Unit 1\n(active, C_bb, L_br, bend)"]
        U2["Unit 2\n(active, C_bb, L_br, bend)"]
        UDots["..."]
        U10["Unit 10\n(active, C_bb, L_br, bend)"]
        U1 --- U2 --- UDots --- U10
    end

    subgraph Operators ["v2 Genetic Operators"]
        PMX["Indexed Multiset PMX"]
        SCR["Hybrid Scramble + Creep Mutation"]
        RNK["Deduplicated Linear Rank Selection"]
    end

    subgraph Phenotype ["Phenotype (Chemical & Physical Layer)"]
        SMI["Deterministic Isomeric SMILES\n(with [C@H] / [C@@H] tags)"]
        SLF["Segment & Chain SELFIES\n(Syntactic Verification)"]
        RDK["RDKit Mol + 10-Segment\nSpatial Thermal Profile"]
    end

    Operators --> Genotype
    Genotype -->|"to_smiles()"| SMI
    Genotype -->|"to_selfies()"| SLF
    SMI --> RDK
```

### 2.2 Per-Unit Gene Schema (`PESegment`)
Each polymer individual (`PERepresentation`) is encoded as a fixed-length chromosome of **10 `PESegment` slots** (`chromosome: List[PESegment]`, length = 10). Each slot represents a local sub-chain block along the polymer backbone:

```python
from dataclasses import dataclass
from typing import Literal, List, Optional

BendDirection = Literal["straight", "left", "right"]

@dataclass(frozen=True)
class PESegment:
    """
    Represents 1 of the 10 modular units along the PE polymer chain.
    Frozen (immutable) so it is hashable for PMX mapping tables.
    """
    active: bool = True
    backbone_carbons: int = 4          # Allowed: {2, 3, 4, 5, 6, 8, 10} carbons in this unit's main chain
    branch_length: int = 0             # Allowed: {0 (linear), 1 (Me), 2 (Et), 4 (Bu), 6 (Hex), 8, 12 (LCB)}
    bend_direction: BendDirection = "straight"  # 'straight' (achiral/trans), 'left' ([C@H]), 'right' ([C@@H])
```

#### Why `frozen=True` and Fixed Length 10?
1. **Hashability for PMX**: Making `PESegment` immutable (`frozen=True`) allows direct equality comparison and dictionary/multiset hashing during Partially Mapped Crossover (PMX).
2. **Variable Chain Length Within a Fixed 10-Slot Chromosome**: By including `active: bool` (with a minimum constraint of $\ge 3$ active units enforced), the polymer can contain anywhere from $3$ to $10$ active units ($6$ to $100$ backbone carbons, plus side chains, covering $M_n \approx 100\text{–}2000\text{ g/mol}$) while keeping the chromosome array strictly length 10 so crossover indices always align between any two parents.
3. **Preservation of Stereochemistry (`bend_direction`)**:
   - When `branch_length > 0`, the branch attaches at the midpoint carbon of the segment (`attach_idx = backbone_carbons // 2`).
   - In SMILES, `bend_direction == "left"` compiles to `[C@H](C...)`, `"right"` compiles to `[C@@H](C...)`, and `"straight"` compiles to `C(C...)`.
   - Even if the installed version of `selfies` downgrades `@`/`@@` tokens during SELFIES encoding, the `PESegment` retains `bend_direction` explicitly in the genotype.

---

## 3. Resolving the GA Technique Mismatches (유전 알고리즘 연산자 간 상호 충돌 분석 및 해결책)

> [!WARNING]
> **Key Research Log Insight (연구노트 핵심 문제점 해결)**
> In your log, you noted: *"유전 알고리즘의 조기 수렴을 예방하려는 과정에서 팀원들이 서로 선택한 다른 테크닉(예를 들어서 Mutation Operator와 Crossover 방식이 상호 호환이 잘 되지 않는다는 점)이 어려움 중의 하나였다."*
> Below are the **four exact mathematical/algorithmic mismatches** between **PMX**, **Scramble Mutation**, **Rank Selection**, and **Polymer Encoding**, along with their concrete solutions for both your code and your research report.

### Mismatch 1: Textbook PMX vs. Non-Permutation Polymer Genes (중복 단위체로 인한 PMX 매핑 무한루프 및 충돌 문제)
* **The Conflict (원인)**:
  * Partially Mapped Crossover (PMX) was originally invented for **permutation problems** (like the Traveling Salesman Problem), where every chromosome is a reordering of the exact same unique set $\{1, 2, \dots, 10\}$ with **zero duplicates**.
  * In a 10-unit polymer chromosome, two units in the same chain can have identical structures (e.g., two linear ethylene blocks `PESegment(True, 4, 0, "straight")`), and Parent A does not contain the same set of segments as Parent B.
  * Applying textbook PMX to polymer segments causes **infinite while-loops** (e.g., when segment $X$ maps to $Y$ at cut slot 3 and $Y$ maps to $X$ at cut slot 5) or fails when a segment outside the cut window does not exist inside the partner's cut window.
* **The Solution: Indexed Multiset-Safe PMX (다중집합 호환 및 사이클 방지 PMX)**
  1. **Occurrence Indexing**: Before running PMX on Parent 1 ($P_1$) and Parent 2 ($P_2$), tag each unit with its occurrence count in that parent: `TaggedGene = Tuple[PESegment, int]`, e.g., `(seg_A, 0)`, `(seg_A, 1)`. Now every slot within a parent is guaranteed to be unique!
  2. **Two-Point Window Swap**: Select two cut points $0 \le c_1 < c_2 \le 10$. Copy $P_2[c_1:c_2]$ into $\text{Child}_1[c_1:c_2]$ and $P_1[c_1:c_2]$ into $\text{Child}_2[c_1:c_2]$.
  3. **Cycle-Safe Mapping Resolution**: Build the partial mapping dictionary `map_2_to_1[P2_tagged[k]] = P1_tagged[k]` for $k \in [c_1, c_2)$. For every exterior index $i \notin [c_1, c_2)$:
     ```python
     candidate = p1_tagged[i]
     visited = {candidate}
     while candidate in child1_window_set and candidate in map_2_to_1:
         next_cand = map_2_to_1[candidate]
         if next_cand in visited:  # Cycle breaker
             break
         visited.add(next_cand)
         candidate = next_cand
     child1[i] = candidate[0]  # Strip occurrence tag and store PESegment
     ```
  4. **Why This Works**: If a polymer has distinct segments that get duplicated by the crossover window, PMX resolves the conflict by mapping back to the displaced counterpart in $P_1$, preserving segment diversity across the chain without ever entering an infinite loop.

### Mismatch 2: Purely Permutative Operators (PMX + Scramble) vs. Allelic Freeze (내부 물성 변이 불가능 문제)
* **The Conflict (원인)**:
  * Both **PMX** and **Scramble Mutation** (Katoch et al., 2021, p. 8101) only **rearrange the spatial order** of existing units (`[Unit_1, ..., Unit_10]`).
  * Neither operator can ever generate a new `branch_length`, a new `backbone_carbons` value, or flip `bend_direction` if that value is not already present! Worse, if a chain converges to 10 identical units, shuffling `[A, A, A, A]` produces `[A, A, A, A]` (a complete no-op).
* **The Solution: Two-Stage Hybrid Scramble-Perturb Mutation (2단계 하이브리드 스크램블-미세변이 연산자)**
  * Whenever an offspring undergoes mutation (rate $p_{\text{mut}} = 0.40$):
    * **Stage A — Topological Scramble (서열 스크램블 변이)**: Select two indices $0 \le i < j \le 10$ (with $2 \le j - i \le 6$) and randomly shuffle the order of segments within `chromosome[i:j]`. This alters whether branches are clustered at one end, alternating, or concentrated in the core.
    * **Stage B — Intra-Unit Parameter Creep (단위체 내부 파라미터 미세변이)**: Within the scrambled sub-window $[i, j]$, each unit independently undergoes parameter perturbation with probability $p_{\text{creep}} = 0.35$, mutating one field:
      * `backbone_carbons`: step up/down in `{2, 3, 4, 5, 6, 8, 10}`
      * `branch_length`: step up/down in `{0, 1, 2, 4, 6, 8, 12}`
      * `bend_direction`: transition between `"straight"`, `"left"`, `"right"`
      * `active`: toggle active status (while enforcing $\sum \text{active} \ge 3$).

### Mismatch 3: Sequence-Reordering GA vs. Position-Invariant Fitness (서열 재배치 연산자와 위치 무관 적합도 함수의 불일치)
* **The Conflict (원인)**:
  * If `fitness.py` only evaluates whole-molecule RDKit descriptors like `Descriptors.MolWt(mol)` and total `[CH1]([#6])([#6])[#6]` count, then permuting the 10 units via Scramble Mutation or PMX changes the chain sequence without changing total mass or total branch count.
* **The Solution: Segment-Resolved Non-Uniform Heating & Neighbor Interaction Scoring**
  * As detailed in Section 4, `fitness.py` evaluates thermal degradation directly across the ordered active segments $u_1, u_2, \dots, u_K$ under spatially non-uniform temperature profiles $T(i)$ and neighbor steric interactions $(u_{i-1}, u_i, u_{i+1})$. Thus, **reordering units via PMX or Scramble Mutation directly changes the polymer's survival score**.

### Mismatch 4: Scramble Fragmentation vs. Loss of Elites under Rank Selection (스크램블 파편화와 우수 해 소실 문제)
* **The Conflict (원인)**:
  * Your log noted: *"Scramble Mutation 연산법의 문제인 해답의 과도한 파편화를 보완하려고..."* Because Scramble Mutation shuffles multiple segments at once, high mutation rates can break apart co-adapted segment blocks (building blocks). If Elitism is completely removed when switching to Rank Selection, the best discovered polymer architecture can be destroyed in the next generation.
* **The Solution: Canonical-Deduplicated Linear Rank Selection + 1-Elite Anchor + Hall-of-Fame**
  * **Deduplication Before Ranking**: Before assigning ranks, filter out duplicate phenotypes (sharing the same Canonical Isomeric SMILES and segment sequence) so clones cannot crowd the breeding pool.
  * **Linear Rank Probability**: For $M$ unique individuals sorted from worst ($r = 1$) to best ($r = M$), compute selection probability with selection pressure $s = 1.5$:
    $$P(r) = \frac{2 - s}{M} + \frac{2(r - 1)(s - 1)}{M(M - 1)}$$
  * **1-Elite Anchor & Hall-of-Fame**: Carry over only the single top individual ($k_{\text{elite}} = 1$, down from v1's 20%) into the next generation to prevent catastrophic forgetting from Scramble fragmentation, while recording top diverse discoveries in an external `HallOfFame` archive.

---

## 4. Fitness Evaluation Engine: Non-Uniform Heating & Processability (`fitness.py`)

### 4.1 Mathematical Formulation of Non-Uniform Heating (불균일 가열 시뮬레이션 모델)
Given an active sequence of $K$ segments $(u_1, u_2, \dots, u_K)$ ($3 \le K \le 10$), we evaluate the polymer across **three spatial temperature profiles** $T_m(i)$ (in Kelvin, centered around twin-screw extrusion melt conditions $T_{\text{ref}} = 220^\circ\text{C} = 493.15\text{ K}$):

1. **Profile 1 — Terminal Friction / End-Heating Gradient ($T_{\text{end}}(i)$)**:
   Models rapid conductive heating and high chain-end mobility at the outer ends of the polymer domain:
   $$T_{\text{end}}(i) = T_{\text{core}} + \Delta T_{\text{end}} \cdot \left(\frac{|2i - (K + 1)|}{K - 1}\right)^2 \quad \left(T_{\text{core}} = 478\text{ K}, \Delta T_{\text{end}} = 40\text{ K}\right)$$
2. **Profile 2 — Core Viscous Dissipation Hotspot ($T_{\text{core\_hot}}(i)$)**:
   Models trapped internal shear heat in the middle of the chain:
   $$T_{\text{core\_hot}}(i) = T_{\text{base}} + \Delta T_{\text{peak}} \cdot \exp\left(-\frac{(i - (K+1)/2)^2}{2\sigma^2}\right) \quad \left(T_{\text{base}} = 483\text{ K}, \Delta T_{\text{peak}} = 45\text{ K}, \sigma = 1.5\right)$$
3. **Profile 3 — Asymmetric Multi-Spot Thermal Spikes ($T_{\text{spike}}(i)$)**:
   Models localized non-uniform hot spots encountered in real plastic recycling melt zones (peaking at relative positions $0.25K$ and $0.75K$).

#### Local Effective Activation Energy $E_{a,\text{eff}}(i)$ for Segment $i$
Each segment $u_i$ starts with a bond dissociation energy barrier $E_{\text{base}}(i)$ based on its primary cleavage pathway:
* **Linear Segment (`branch_length == 0`)**: Secondary $\text{C–H}$ / $\text{C–C}$ backbone stability $\rightarrow E_{\text{base}}(i) = 410.0\text{ kJ/mol}$.
* **Branched Segment (`branch_length > 0`)**: Tertiary $\text{C–H}$ junction site ($R_3\text{C–H}$) vulnerable to hydrogen abstraction and $\beta$-scission $\rightarrow E_{\text{base}}(i) = 390.0\text{ kJ/mol}$.

This barrier is then modulated by **four local structural modifiers**:
$$E_{a,\text{eff}}(i) = E_{\text{base}}(i) + \Delta E_{\text{end}}(i) + \Delta E_{\text{cluster}}(i) + \Delta E_{\text{stereo}}(i) + \Delta E_{\text{spacer}}(i)$$

| Modifier Term | Physical / Chemical Meaning | Formula / Rule |
| :--- | :--- | :--- |
| **$\Delta E_{\text{end}}(i)$** | **Chain-End Defect Vulnerability**: Terminal segments ($i=1$ or $i=K$) have higher free volume and unzipping risk; mitigated as total $M_n$ increases. | $-8.0 \cdot \exp(-M_n / 1200)\text{ kJ/mol}$ if $i \in \{1, K\}$, else $0$ |
| **$\Delta E_{\text{cluster}}(i)$** | **Adjacent Branch Radical Transfer Penalty**: If both $u_i$ and $u_{i-1}$ (or $u_{i+1}$) are branched, close tertiary carbons facilitate intramolecular radical transfer (backbiting) and localized steric strain. | $-6.0\text{ kJ/mol}$ for each immediately adjacent branched unit ($u_{i-1}, u_{i+1}$) |
| **$\Delta E_{\text{stereo}}(i)$** | **Stereochemical / Bending Packing Effect**: Alternating `left`/`right` kinks on spaced branches act as shock-absorbing free-volume buffers, whereas uniform cis-like crowding or very long branches ($\text{LCB} \ge 8$) increase entanglement scission stress. | $+3.5\text{ kJ/mol}$ if spaced alternating `left`/`right` short branch ($L \in \{1,2,4\}$); $-4.5\text{ kJ/mol}$ if $\text{LCB} \ge 8$ |
| **$\Delta E_{\text{spacer}}(i)$** | **Backbone Spacer Cushion**: Longer linear backbone spacers (`backbone_carbons >= 6`) distribute thermal vibration energy across more secondary $-\text{CH}_2-$ bonds. | $+0.5 \cdot (\text{backbone\_carbons} - 4)\text{ kJ/mol}$ |

#### Segment Scission Probability & Thermal Survival Score ($S_{\text{thermal}}$)
For profile $m \in \{1, 2, 3\}$ and segment $i \in \{1, \dots, K\}$, the calibrated Arrhenius cleavage risk is:
$$p_{m}(i) = \text{clip}\left(A_0 \exp\left(-\frac{E_{a,\text{eff}}(i) - E_{\text{ref}}}{R_{\text{eff}} \cdot T_m(i)}\right), 0, 1\right)$$
The probability that the chain survives profile $m$ without catastrophic backbone snapping is:
$$S_{\text{thermal}, m} = \prod_{i=1}^{K} \left(1 - p_m(i)\right)^{w_i}$$
where $w_i$ weights core scissions higher than peripheral scissions (since snapping the middle of a polymer drops $M_n$ by $50\%$, whereas end cleavage loses only a small fragment!). Averaging across the three non-uniform heating profiles yields $S_{\text{thermal}} \in [0, 1]$.

---

### 4.2 Processability & Rheological Balance Score ($S_{\text{process}}$)
To prevent the GA from converging to an unprocessable, ultra-high-viscosity linear rod before the CFD extruder module is added in Phase 2B, we include an analytical **Melt Processability Proxy**:

1. **Zero-Shear Viscosity & Shear-Thinning Balance ($\eta_{\text{proxy}}$)**:
   - Pure linear chains with high $M_n$ exhibit steep zero-shear viscosity growth ($\eta_0 \propto M_w^{3.4}$) and poor shear thinning, leading to viscous overheating during extrusion.
   - Controlled Short-Chain Branching ($\text{SCB}$, $L \in \{1, 2, 4\}$, characteristic of LLDPE/mLLDPE) and controlled `left`/`right` bending lower crystallinity and melting temperature $T_m$ into an optimal recycling processing window ($T_m \in [112^\circ\text{C}, 128^\circ\text{C}]$, density $\rho \in [0.920, 0.945]\text{ g/cm}^3$).
2. **Molecular Weight Target Window ($S_{M_n}$)**:
   - Uses a bell/plateau response peaking around `target_mn` (e.g., $800\text{–}1400\text{ g/mol}$ in the 10-segment model scale), penalizing both degraded oligomers ($M_n < 400\text{ g/mol}$) and overly viscous ultra-heavy chains.
3. **Pluggable CFD-kMC Extruder Hook (`CFDExtruderEvaluator`)**:
   - Defined as an optional strategy interface in `fitness.py`:
     ```python
     class CFDExtruderHook:
         """Placeholder interface for Phase 2B CFD-kMC Extruder Simulation."""
         def evaluate_extrusion_retention(self, pe: PERepresentation) -> Optional[float]:
             return None  # Returns float in [0.0, 1.0] when implemented in Phase 2B
     ```
   - Composite Fitness Formula:
     $$\text{Fitness} = w_{\text{thermal}} S_{\text{thermal}} + w_{\text{process}} S_{\text{process}} + w_{M_n} S_{M_n} + w_{\text{cfd}} S_{\text{cfd}}$$
     (In Phase 2A, $w_{\text{thermal}} = 0.45$, $w_{\text{process}} = 0.30$, $w_{M_n} = 0.25$, $w_{\text{cfd}} = 0.0$).

---

## 5. Module-by-Module Implementation Specification (`codebase/PE/`)

### 5.1 Directory Structure
```text
codebase/PE/
├── __init__.py
├── representation.py   # PESegment, PERepresentation (10-unit genotype -> SMILES & SELFIES)
├── validator.py        # RDKit validation, isomeric canonicalization, structural classification (LDPE/LLDPE/HDPE)
├── fitness.py          # Non-uniform heating profiles, Arrhenius scission, processability proxy, CFD hook
├── ga_generator.py     # Deduplicated Linear Rank Selection, Indexed Multiset PMX, Hybrid Scramble-Perturb Mutation
├── visualizer.py       # CSV export, 2D RDKit drawings, Non-Uniform Heating vulnerability heatmap, GA diversity curves
├── main.py             # CLI runner with configurable GA & thermal parameters
└── tests/
    └── test_pe_v2.py   # Unit tests for 10-unit encoding, PMX cycle-safety, Scramble+Creep, and position-sensitive fitness
```

### 5.2 Detailed Class & Method Specifications

#### A. `codebase/PE/representation.py`
* **`PESegment`**:
  * Fields: `active: bool`, `backbone_carbons: int`, `branch_length: int`, `bend_direction: BendDirection`.
  * `to_smiles_fragment() -> str`: Generates the SMILES string for this single unit. If `not active`, returns `""`. If `branch_length == 0`, returns `"C" * backbone_carbons`. If `branch_length > 0`, places the branch at `mid = backbone_carbons // 2` with stereochemical tag `[C@H]` (`left`), `[C@@H]` (`right`), or `C` (`straight`).
  * `to_selfies_fragment() -> str`: Encodes the segment's SMILES fragment via `selfies.encoder()`.
* **`PERepresentation`**:
  * Fixed attribute: `segments: List[PESegment]` of length `MAX_UNITS = 10`.
  * Enforces at least `MIN_ACTIVE_UNITS = 3` active segments on initialization/repair.
  * `active_segments -> List[PESegment]`: Returns `[s for s in self.segments if s.active]`.
  * `to_smiles() -> str`: Concatenates `s.to_smiles_fragment()` for all active segments.
  * `to_selfies() -> str`: Encodes full chain SMILES into SELFIES (with per-segment SELFIES list `to_segment_selfies()`).
  * `genotype_signature() -> Tuple`: Returns a hashable tuple of the active segments for fast deduplication alongside Canonical Isomeric SMILES.

#### B. `codebase/PE/ga_generator.py`
* **`PEGAGenerator`**:
  * `select_parents_rank(scored_pop) -> List[PERepresentation]`:
    * Deduplicates `scored_pop` by `(canonical_smiles, genotype_signature)`.
    * Sorts unique candidates by `fitness_score` ascending ($r = 1 \dots M$).
    * Computes Linear Rank probabilities $P(r)$ with selection pressure $s = 1.5$ and samples parents via `random.choices(unique_pop, weights=probs, k=2)`.
  * `crossover_pmx(parent1: PERepresentation, parent2: PERepresentation) -> Tuple[PERepresentation, PERepresentation]`:
    * Implements **Indexed Multiset-Safe PMX** on the 10-slot `segments` arrays of `parent1` and `parent2`.
    * Guarantees no infinite loops even when segments repeat within or across parents, and repairs `MIN_ACTIVE_UNITS = 3` if needed.
  * `mutate_scramble_hybrid(individual: PERepresentation) -> PERepresentation`:
    * Selects a random slice `[i:j]` ($2 \le j - i \le 6$) of the 10 segments.
    * **Scramble Step**: Shuffles the order of `segments[i:j]` (ensuring that if all elements in `[i:j]` were identical, at least one is perturbed first).
    * **Creep Step**: Perturbs internal attributes (`backbone_carbons`, `branch_length`, `bend_direction`, or `active`) within `[i:j]` with probability `creep_rate = 0.35`.
  * `HallOfFame`: Tracks top $K$ unique polymers across all generations so high exploration never loses the global optimum.

#### C. `codebase/PE/fitness.py`
* **`PEFitnessEvaluator`**:
  * `evaluate_non_uniform_heating(pe: PERepresentation) -> Dict[str, Any]`:
    * Computes the 3 spatial temperature profiles (`end_heated`, `core_hotspot`, `localized_spikes`) over `pe.active_segments`.
    * Calculates per-segment effective activation energy $E_{a,\text{eff}}(i)$ incorporating `branch_length`, terminal position ($i=1, K$), neighbor branch clustering ($i-1, i+1$), and stereochemical bending (`left`/`right` alternation).
    * Returns per-segment survival probabilities and overall `thermal_survival_score`.
  * `evaluate_processability(pe: PERepresentation, mw: float, num_tertiary: int) -> Dict[str, Any]`:
    * Estimates polymer density $\rho$ ($\text{g/cm}^3$), crystallinity $\%$, melting point $T_m$ ($^\circ\text{C}$), PE class (`HDPE`, `LLDPE`, `LDPE`), and `processability_score`.
  * `evaluate_properties(pe: PERepresentation) -> Dict[str, Any]`:
    * Combines `thermal_survival_score`, `processability_score`, `mn_score`, and optional `cfd_hook` score into `fitness_score`.

---

## 6. Verification & Experiment Plan for Next Session (다음 차시 실행 및 검증 계획)

1. **Unit & Algorithmic Verification (`pytest codebase/PE/tests/test_pe_v2.py`)**:
   - **Test 1 (10-Unit Encoding & Stereochemistry Preservation)**: Verify that `PERepresentation` with `left`/`right` branches compiles to valid RDKit Isomeric SMILES (`[C@H]`, `[C@@H]`) and SELFIES without losing segment properties across generations.
   - **Test 2 (PMX Cycle Safety on Duplicate Segments)**: Run 1,000 randomized PMX crossovers on parents containing duplicate segments to verify 0 infinite loops and 100% valid 10-unit offspring.
   - **Test 3 (Position Sensitivity of Non-Uniform Heating)**: Construct two constitutional isomers with the **exact same $M_n$ and exact same number of branches**, where Isomer A clusters all branches at the hot chain ends/core hotspot and Isomer B spaces short branches evenly with alternating `left`/`right` kinks. Verify that `PEFitnessEvaluator` assigns a significantly higher thermal survival score to Isomer B.
2. **Baseline vs. v2 Comparative Simulation Run**:
   - Run `python codebase/PE/main.py --generations 30 --pop_size 40` and export:
     - `output_pe/pe_v2_optimization_results.csv` (including PE class classification: LDPE / LLDPE / HDPE, per-segment layout, thermal survival, and processability score).
     - `output_pe/top_pe_v2_candidates.png` (2D chemical structures + segment profiles).
     - `output_pe/non_uniform_heating_profile.png` (visualizing how the top polymer survives the spatial temperature gradients).
