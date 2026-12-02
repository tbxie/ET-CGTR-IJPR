# Bounded Conflict-Group Action Repair for Decentralized Multi-AGV Material Flow in Congested Production Systems (ET-CGTR)

Official algorithm implementation, baseline controllers, frozen actor checkpoints, hyperparameter configurations, and scenario manifests for:

> **Bounded conflict-group action repair for decentralized multi-AGV material flow in congested production systems**  
> *Tingbo Xie, Xifan Yao, Yumin Ma, and Kun Hu*

---

## Overview

Decentralized automated guided vehicle (AGV) policies often propose actions that are individually legal under local topology masks yet jointly incompatible at shared corridors, junctions, and machine docks. **ET-CGTR** provides a bounded, drop-in execution-time repair layer between fixed learned actors and a shared whole-fleet transition commit:

1. **Proposal-induced interaction grouping (`ctrl_marl_sim/et_cgtr_core.py`)**: Seven spatiotemporal coupling relations construct a local interaction graph over active vehicles, deterministically splitting connected components larger than the group cap ($m \le 4$).
2. **Conflict-group two-step lexicographic selection (`CG-CTLR`: `M9-Native` at $K=2$, `M9-Tuned` at $K=3$)**: Evaluates joint action candidates over a two-step horizon using a non-compensatory ten-entry lexicographic order (placing first- and second-step conflicts strictly ahead of group progress, waiting, and actor deviation), with prefix beam pruning ($B = 8$) at $m = 4$.
3. **Shared recursive whole-fleet reservation commit (`tools/resolver.py`)**: Reverts illegal, vertex-conflicting, and edge-swapping moves to `Stay`, reserves stationary source cells, and propagates rejections recursively to a fixed point before atomic commitment.

---

## Repository Structure

```text
ET-CGTR-IJPR/
├── verify_reproduction.py        # Self-test of commit invariants, all 40 .npz checkpoints, scenario manifests & inference engine
├── run_quickstart.py             # Closed-loop simulator entrypoint (runs demo episodes or full benchmark panels from manifest)
├── requirements.txt              # Minimal Python dependencies (Python >= 3.10, numpy >= 1.24)
├── LICENSE                       # MIT License
├── ctrl_marl_sim/                # Core ET-CGTR selector, 7-relation graph, CTLR generator, SACT, CJAP & ROS2/Gazebo adapter
├── tools/                        # Recursive whole-fleet commit (resolver.py), Local PIBT & Shield baselines (methods.py),
│                                 # production & navigation simulators, exact 2^20 sign-flip & crossed-bootstrap inference
├── source/                       # Reference production-coupling and ROS/Gazebo runners
└── assets/
    ├── configs/                  # Frozen hyperparameters, training strategy, locked method configs & Gazebo controller config
    ├── weights/                  # All 40 frozen NumPy actor checkpoints (20 original + 20 training-aware, seeds 1001-1010)
    ├── generated/                # Frozen navigation map geometries (scenarios.json)
    ├── production/               # Dock mappings, κ clock calibration, and nominal machine/transport schedules
    ├── scenarios/                # Input scenario & seed manifest (SCENARIO_MANIFEST.csv) and 4-32 AGV overlap topologies
    └── case_E6/                  # Footwear warehouse Z1 grid map, coordinate audit, and 60-workday order-picking waves
└── results/
    ├── production_and_discrete/  # Episode-level ledger (11,724 runs) + policy-cluster & scenario-level stratified tables
    ├── ros_gazebo/               # 768-episode (700 accepted) 4-arm Gazebo attribution ledgers + M16 1,750-frame replay summary
    └── warehouse_case/           # 36-workday confirmation & 24-workday archived paired results
```

---

## Quick Start

### 1. Install Dependencies

Only **Python $\ge$ 3.10** and **NumPy** are required for discrete navigation, production-coupling, warehouse simulation, and statistical inference:

```bash
pip install -r requirements.txt
```

### 2. Verify Algorithm Invariants, Weights & Scenario Inputs (~2 seconds)

```bash
python verify_reproduction.py
```

Verifies:
- `resolve_joint` across deterministic chain/swap/parked-AGV fixtures and **1,024 randomized multi-AGV grids** against a naive fixed-point oracle (`0` duplicate-cell or swap commits);
- All **40 frozen `.npz` actor checkpoints** (`IPPO-Local` and `MAPPO/Base`, seeds `1001–1010`, original and training-aware) and locked `ET-CGTR` parameters;
- All input scenario definitions in `assets/scenarios/SCENARIO_MANIFEST.csv`;
- The exact $2^{20}$ policy-cluster sign-flip and 10,000-replicate crossed-bootstrap statistical inference module (`tools/inference.py`).

### 3. Run Closed-Loop Simulations

Run representative closed-loop episodes across **(1) Production Coupling**, **(2) 16-AGV Route-Overlap Navigation**, and **(3) Footwear Manufacturer Warehouse Case Study**:

```bash
python run_quickstart.py
```

To reproduce any full benchmark panel (or a subset via `--limit`) from `assets/scenarios/SCENARIO_MANIFEST.csv`:

```bash
# Example: run 20 episodes from the 2x2 factorial production panel
python run_quickstart.py --panel C2_P48_FACTORIAL --limit 20 --out factorial_sample.csv

# Available panels in SCENARIO_MANIFEST.csv:
#   C1_R8_FULL          (Production-coupling main benchmark: M2, M9-Native, M9-Tuned, LOCAL_PIBT)
#   C2_P48_FACTORIAL    (2x2 decision-unit x lookahead factorial)
#   C2_P48_MATCHED      (Matched <=8 joint-evaluation budget & minimum-change shield controls)
#   C4_P168_DISTURBANCE (Lognormal travel-time disturbance CV = 0%, 10%, 20%)
#   C4_P48_2H2          (Extended 2H2 horizon evaluation)
#   C4_SCALE            (4-32 AGV route-overlap scalability benchmark)
#   C3_CASE_CONFIRM     (36-workday footwear warehouse confirmation study)
```

---

## External Source Datasets (Public CC BY 4.0)

Derived grid maps, calibrated schedules, and parsed wave inputs are included in `assets/` for standalone execution. Raw upstream third-party datasets are publicly archived at:

1. **Simultaneous Machine and AGV Scheduling Benchmark** (Wang 2022, *Figshare*):  
   https://doi.org/10.6084/m9.figshare.20076467 (`JobSetofBenchmark.xlsx`, `LayoutofBenchmark.xlsx`)
2. **Footwear Manufacturing Company Warehouse Order-Picking Dataset** (Furlan de Assis 2024, *Mendeley Data* V1; Furlan de Assis, de Paula Ferreira, and Ouhimmou 2025, *Data in Brief*):  
   https://doi.org/10.17632/pf2w725pw3.1 and https://doi.org/10.1016/j.dib.2025.111837

---

## ROS 2 / Gazebo Continuous-Physics Suite

Continuous differential-drive experiments (`ctrl_marl_sim/experiment_node_v12.py`, `source/ros_v12_experiment_reference.py`, and frozen controller/world settings in `assets/configs/FROZEN_CONTROLLER_V11.json` & `ROS_SCENARIOS.json`) target **Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic** with a $0.05\text{ s}$ ($20\text{ Hz}$) low-level control cycle.

---

## License

Released under the [MIT License](LICENSE). Third-party benchmark inputs remain subject to their respective original CC BY 4.0 licences cited above.
