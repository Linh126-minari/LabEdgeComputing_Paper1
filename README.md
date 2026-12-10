# Secure, Cost-Effective Task Offloading in Vehicular Edge Computing via Constrained DRL and AF-CDRL

Official implementation and manuscript package for **Paper 1**:
> *Joint Optimization of Security Strength, Dynamic Pricing, and Resource Allocation for Task Offloading in Vehicular Edge Computing: A Constrained DRL Approach*

## Overview

This repository provides a reproducible simulation environment, constrained Deep Reinforcement Learning (DRL) algorithms, real-world Sim-to-Real mobility evaluation (Rio de Janeiro municipal bus GPS traces), and an Overleaf-ready LaTeX manuscript package.

### Key Components
- **Two-Tier Security Paradigms:** Paillier homomorphic encryption for honest-but-curious roadside MEC servers and dynamic block-length ciphers ($N_u \in \{8, 16, 32, 64\}$ bits) against physical V2V eavesdroppers.
- **Closed-Form KKT DVFS Solver:** Exact $O(1)$ convex optimization of onboard encryption and local CPU frequencies ($f_{\mathrm{en}}^*, f_l^*$) decoupled from discrete offloading decisions.
- **PID-Lagrangian Dueling Double DQN (`PID-LagrangianDQN`):** Adaptive dual multiplier control that satisfies hard deadline ($\delta_T = 5.0\%$) and energy ($\delta_E = 10.0\%$) constraints without the over-conservative policy trap of fixed-penalty baselines or limit cycling of classical RCPO.
- **Asynchronous Federated Constrained DRL (`AF-CDRL`):** Multi-vehicle decentralized framework combining edge vehicle-density sensing ($\rho_{ej}$), multi-core Erlang-C ($M/M/n_c$) server queueing, inference-phase early stopping ($\tau_{\mathrm{stop}} = 0.03$), and exponential staleness-weighted aggregation ($w_u \propto |\mathcal{D}_u| e^{-\alpha_{\mathrm{stale}} \tau_u}$).

---

## Repository Structure

```text
LabEdgeComputing_Paper1/
├── paper/                  # Overleaf-ready manuscript package
│   ├── LabEdgeComputing.tex
│   ├── references.bib
│   ├── params_table.tex
│   └── figures/            # Publication-quality figures (300 DPI)
├── slides/                 # HUST-branded LaTeX Beamer presentation (24 slides)
│   ├── presentation.tex    # Detailed deck with IEEE-style TikZ diagrams & Appendix
│   ├── presentation.pdf    # Compiled 16:9 presentation PDF
│   ├── beamer*hust.sty     # Custom HUST Beamer theme files
│   ├── res/                # Official HUST 16:9 visual assets
│   └── figures/            # Experimental figures (300 DPI)
├── configs/                # Hydra configs + params_master.yaml (single source of truth)
├── src/                    # Core simulator, agents, federated aggregators, baselines, security
│   ├── env/                # VehicularEdgeEnvironment, Erlang-C queueing, channel, mobility
│   ├── agents/             # Dueling Double DQN, PID-Lagrangian controller, MADDPG
│   ├── algorithms/         # FedAvgAggregator, AsyncFedAggregator (staleness weighting)
│   ├── baselines/          # Heuristic, Greedy, CMSO, GBD, Paper-A Alg. 1
│   ├── security/           # Paillier & block cipher overhead/leakage models
│   └── utils/              # Logging, seeding, metrics
├── scripts/                # Calibration, Sim-to-Real evaluation, table/figure generation
├── tests/                  # Unit & invariant test suite (pytest)
├── notebooks/              # Google Colab training & data exploration notebooks
├── train/                  # Recorded experimental outputs (eval CSVs, plots, run histories)
├── docs/                   # Architecture evaluations, theory notes, Colab guide & phase reports
├── references_pdf/         # Reference papers ([A], [B], [P1], [P2], [P3])
├── train.py                # Main training entry point (single-agent & federated)
└── requirements.txt        # Python dependencies
```

---

## Headline Results

### 1. Single-Agent Sim-to-Real Transfer (Rio Bus GPS Traces, 6.94M Fixes)
| Domain (Train $\to$ Test) | Model | Total Cost (cents) | Deadline Viol. (%) | Energy Viol. (%) |
| :--- | :--- | :---: | :---: | :---: |
| Real $\to$ Real | **PID-LagrangianDQN** | **0.14001 ± 0.003** | 1.90% | 8.05% |
| Real $\to$ Real | DuelingDQN (Fixed Penalty) | 0.14540 ± 0.002 | 1.88% | 8.08% |
| Synthetic $\to$ Real | **PID-LagrangianDQN** | **0.14123 ± 0.003** | 1.85% | 8.07% |
| Synthetic $\to$ Real | DuelingDQN (Fixed Penalty) | 0.14767 ± 0.003 | 1.83% | 8.02% |

- **Cost reduction:** $-3.71\%$ (Real $\to$ Real) to $-4.36\%$ (Synthetic $\to$ Real), slashing remote service cost by $-22.49\%$ and security risk cost by $-33.35\%$, with a Sim-to-Real gap of only **$0.87\%$**.

### 2. Multi-Agent High-Load Federated Evaluation ($U=15, \lambda=1.0, s_u \in [300, 1000]$ kbit)
| Framework | Final Reward | Bellman Loss | Deadline Viol. (%) | Avg Task Delay (s) |
| :--- | :---: | :---: | :---: | :---: |
| FedAvg (Sync Baseline) | $-182.92 \pm 2.16$ | $0.0282$ | $3.45\%$ | $0.9954\text{ s}$ |
| **AF-CDRL (Proposed Async)** | **$-181.90 \pm 3.71$** | **$0.0255$ ($-9.57\%$)** | **$4.03\%$ ($< 5.0\%$)** | **$0.9944\text{ s}$** |

---

## Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Single-Agent Training (`PID-LagrangianDQN`)
```bash
python train.py agent=lagrangian_dqn env.constraints.penalty_mode=external general.num_episodes=150
```

### 3. Multi-Agent High-Load Training (`AF-CDRL`)
```bash
python train.py agent=lagrangian_dqn env.constraints.penalty_mode=external \
  +env.edge_density.enabled=true +env.queueing.enabled=true \
  task_size_min.value=307200 task_size_max.value=1024000 \
  task_arrival_rate.value=1.0 num_users.value=15 \
  federated.enabled=true federated.async_enabled=true \
  federated.num_agents=5 federated.aggregation_interval=5 general.num_episodes=150
```

### 4. Compile Manuscript (Overleaf or TeX Live)
Upload the `paper/` directory directly to Overleaf (main file: `LabEdgeComputing.tex`), or compile locally:
```bash
cd paper
pdflatex LabEdgeComputing.tex
bibtex LabEdgeComputing
pdflatex LabEdgeComputing.tex
pdflatex LabEdgeComputing.tex
```

### 5. Compile Presentation Slides (HUST Beamer)
Compile `slides/presentation.tex` locally (2 passes for TOC & page totals) using MiKTeX or TeX Live:
```bash
cd slides
pdflatex presentation.tex
pdflatex presentation.tex
```

### 6. Run Tests
```bash
pytest tests/
```
