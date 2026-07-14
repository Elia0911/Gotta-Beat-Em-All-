# Pokémon Battle Automation: PPO vs. DQN

A reinforcement learning project comparing **Proximal Policy Optimization (PPO)** and **Deep Q-Networks (DQN)** on automated Pokémon battles in Pokémon FireRed, running on a live mGBA emulator.

> MSc Data Science & Artificial Intelligence — Université Côte d'Azur, SophiaTech Campus
> Eli Oun & Ismaïl Alsaïdi — March 2026

---

## Overview

This project trains an RL agent to win 1-vs-1 Pokémon battles efficiently. Pokémon battles are a turn-based adversarial game that is stochastic, has hidden information, and offers an enormous space of team and move combinations — making them a natural sequential decision-making problem under uncertainty.

We frame the battle as an MDP and compare two model-free deep RL algorithms (PPO and DQN) under two reward schemes (hybrid step-shaped vs. terminal-only).

The agent reads battle variables directly from a running Pokémon FireRed emulator (mGBA), builds a feature vector, and issues actions as **macros** — short sequences of button presses that navigate the in-game menus and confirm a choice.

## How It Works

```
Running emulator (mGBA)
        │  scraper.lua        (reads battle memory)
        ▼
FireRedBattleEnv (gym.Env)  ──►  pokemon_env.py
        │                             ▲
        │ action_executor.py          │ actions
        ▼                             │
   Emulator inputs  ◄──────────────  Agent (Actor / Critic networks)
```

- **`scraper.lua`** — reads battle state from emulator memory
- **`pokemon_env.py`** — defines `FireRedBattleEnv(gym.Env)`, the Gym-compatible environment
- **`action_executor.py`** — translates discrete actions into emulator button-press macros
- **Agent** — PPO (actor/critic) or DQN (Q-network / target network)

## Repository Structure

```
.
├── scraper.lua              # Reads battle state from mGBA memory
├── pokemon_env.py           # FireRedBattleEnv(gym.Env) definition
├── action_executor.py       # Maps discrete actions to button-press macros
├── train.py                 # Training entry point (PPO / DQN)
├── evaluate.py              # Deterministic test-episode evaluation
├── requirements.txt
└── README.md
```

> Adjust the file list above to match your actual repo layout.

## Setup

### Prerequisites

- Python 3.9+
- [mGBA](https://mgba.io/) emulator with Lua scripting support
- A legally-obtained Pokémon FireRed ROM

### Installation

```bash
git clone https://github.com/<your-username>/pokemon-ppo-vs-dqn.git
cd pokemon-ppo-vs-dqn
pip install -r requirements.txt
```

### Running

1. Launch mGBA with the FireRed ROM.
2. Load `scraper.lua` in mGBA's scripting console to expose battle state.
3. Train an agent:

```bash
python train.py --algo ppo --reward hybrid      # or --algo dqn, --reward terminal
```

4. Evaluate:

```bash
python evaluate.py --algo ppo --checkpoint path/to/model
```

> Command-line flags above are illustrative — update them to match your scripts.

## Problem Formulation (MDP)

**State** — a feature-based observation vector built from battle variables:
- Own active Pokémon: species, HP%, status, moves, PP
- Opponent active Pokémon: species, HP%, status
- Team: species, HP%, status, moves, PP

**Action space** — discrete actions:
- Classic state: 4 attacks + 5 switches
- Special states: keep current Pokémon, advance text
- Each action is executed as a macro (button-press sequence through the menus)

**Reward** — combines step-level shaping and terminal outcomes:

```
r_t = 0.5 · (ΔHP_opponent / 100) − 0.5 · (ΔHP_own / 100)
      + 20·1[opponent faints] − 20·1[own faint] − 0.01
```

- Episode: **Win** +100 / **Loss** −100
- Per step: reward for reducing opponent HP%, penalty for losing own HP%, +20 for fainting an opponent, −20 for own faint, −0.01 step penalty
- Two schemes compared: **Hybrid** (full step shaping) vs. **Terminal-only** (episode reward only)

## Algorithms

### PPO (Proximal Policy Optimization)

Model-free, on-policy. Learns from fresh trajectories sampled from the current policy and uses a clipped objective to stabilize updates. Stable in noisy/stochastic environments and a good fit for structured observations with discrete masked actions, but less sample-efficient than off-policy methods.

| Hyperparameter | Value |
|---|---|
| Learning rate | 3e-4 |
| γ (discount) | 0.995 |
| Clip range | 0.2 |
| Policy net (pi) | [256, 256] |
| Value net (vf) | [256, 256] |
| Entropy coef | 0.02 |
| Train frequency | 100 steps |
| N episodes | 14 (hybrid) / 10 (terminal), after early stopping |

### DQN (Deep Q-Network)

Model-free, off-policy. Learns from experience replay, uses a target network for stable Q-value targets, and optimizes the Bellman equation. Sample-efficient with stable convergence, but prone to overestimation bias and memory-intensive.

| Hyperparameter | Value |
|---|---|
| Learning rate | 1e-4 |
| γ (discount) | 0.99 |
| Policy net (pi) | [256, 256] |
| ε-decay | 0.995 (per episode) |
| ε range | 1.0 → 0.05 |
| τ (soft update) | 0.005 |
| Train frequency | 4 steps |
| N episodes | 6 (hybrid) / 11 (terminal) |

## Results

Deterministic test episodes, hybrid vs. terminal (episode-only) rewards:

| Algorithm | Reward scheme | Win rate | Return (mean) | Return (std) | Return (range) | Length (mean) | Length (std) |
|---|---|---|---|---|---|---|---|
| **PPO** | Hybrid | 1.00 | 51.462 | 12.680 | 36.820 – 58.830 | 46.333 | 3.055 |
| **PPO** | Episode | 1.00 | 99.800 | 0.087 | 99.750 – 99.900 | 32.667 | 13.650 |
| **DQN** | Hybrid | 0.667 | 19.247 | 87.129 | −80.72 – 79.05 | 50.667 | 3.215 |
| **DQN** | Episode | 1.00 | 99.76 | 0.0 | 99.76 – 99.76 | 24.0 | 0.0 |

**Takeaways:**
- **PPO** — stable training dynamics, win rate 1.0 under both reward schemes, consistently solves the environment.
- **DQN** — noisy returns under hybrid rewards (win rate 0.67), but produces the shortest episodes (24 steps) and shows strong off-policy efficiency once a winning path is found.
- **Reward scheme** — terminal-only outperformed hybrid, pushing agents toward faster, more decisive wins.

## Perspectives

**Richer agents & environments**
- Enrich state with type matchups, stat boosts, move history
- Model opponents explicitly (policy or behavior cloning)
- Compare structured state vs. raw visual observations
- Scale from a single controlled fight to general battles

**Training, rewards & evaluation**
- Longer training to reach deeper tactical policies
- Refine reward shaping to avoid reward hacking and handle RNG
- More robust emulator scraping and failure recovery
- Test RNNs, hierarchy, curriculum, self-play, and intrinsic exploration
- Evaluate against strong baselines (rule-based bots, humans)

## Authors

- **Eli Oun**
- **Ismaïl Alsaïdi**

MSc Data Science & Artificial Intelligence, Université Côte d'Azur (SophiaTech Campus) — Reinforcement Learning project, presented March 16th 2026.
