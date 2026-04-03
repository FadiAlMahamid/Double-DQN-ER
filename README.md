# Double DQN with Experience Replay: Atari Breakout

A **Double Deep Q-Network (Double DQN)** implementation with **Experience Replay** applied to `BreakoutNoFrameskip-v4` from OpenAI Gymnasium. This project implements the key innovations from the DeepMind DQN literature: a **Replay Buffer** to break temporal correlations, a **Target Network** to stabilize Q-value targets, and **Double DQN action selection** to reduce overestimation bias.

## Project Overview

The agent learns to play Atari Breakout using a convolutional neural network to approximate Q-values. The implementation incorporates three key components:

1. **Experience Replay Buffer** — A memory-efficient buffer that stores individual frames (uint8) and reconstructs stacked states on demand, breaking the correlation between consecutive samples while minimizing memory usage.
2. **Target Network** — A periodically-updated frozen copy of the policy network provides stable TD targets, solving the moving target problem.
3. **Double DQN** — The policy network *selects* the best next action, but the target network *evaluates* that action's Q-value. This decoupling reduces the overestimation bias inherent in standard DQN (van Hasselt et al., 2016).

### Core Features

- **Modular Architecture:** Separated into distinct files for the environment, agent, network, replay buffer, utilities, and training logic.
- **Step-Based Training Loop:** Training runs for a fixed number of agent steps (not episodes), matching the original DeepMind approach. All logging, checkpointing, and epsilon decay are step-based.
- **YAML Configuration:** All hyperparameters, paths, and execution modes are controlled via `config.yaml` — no need to edit code between experiments.
- **GPU/MPS Support:** Automatic device detection for CUDA, Apple Silicon (MPS), or CPU fallback.
- **Persistent Storage:**
  - `.pth` files store the trained model weights.
  - `.npz` files store the full training history (rewards, losses, step count).
- **Resume Training:** Interrupt training at any time (Ctrl+C) and resume from the last checkpoint without losing progress.
- **Visualization:** Automatic generation of reward and loss training curves at each checkpoint, plus a deployment mode with action distribution logging.

---

## Project Structure

```
Double-DQN-ER/
├── config.yaml            # All hyperparameters and settings
├── q_network.py           # CNN architecture (DeepMind 2015 style)
├── replay_buffer.py       # Memory-efficient Experience Replay Buffer
├── dqn_agent.py           # Double DQN agent (policy + target networks)
├── environment.py         # Gym environment setup with Atari preprocessing
├── utils.py               # Config loading, plotting, and deployment visualization
├── training_script.py     # Step-based training loop and main entry point
└── double_dqn_results/    # Generated outputs (model, history, plots)
```

---

## Key Components

| Component | Purpose |
|---|---|
| **Experience Replay Buffer** | Stores individual frames (uint8) and reconstructs stacked states on demand, breaking temporal correlation while minimizing memory usage |
| **Target Network** | A frozen copy of the policy network, updated every 10,000 steps, provides stable TD targets |
| **Double DQN Action Selection** | Policy network selects the best action; target network evaluates it — reduces overestimation bias |
| **Dedicated Warmup** | `train()` calls `warmup()` internally to fill the replay buffer with random-action transitions before the training loop begins, avoiding per-step buffer-size checks during learning |
| **Periodic Checkpointing** | Saves model, history, and training plots every 100,000 steps to protect against crashes |

### Double DQN Target Calculation

```
Standard DQN:   target = rₜ + γ · maxₐ' Q_target(sₜ₊₁, a')
Double DQN:     target = rₜ + γ · Q_target(sₜ₊₁, argmaxₐ' Q_policy(sₜ₊₁, a'))
```

The key insight: using the policy network to *select* the action and the target network to *evaluate* it prevents the max operator from systematically overestimating Q-values.

---

## Getting Started

### Prerequisites

- Python 3.10+
- PyTorch
- Gymnasium with Atari support (`ale-py`)
- NumPy, Matplotlib, PyYAML

### Installation

```bash
pip install torch gymnasium ale-py numpy matplotlib pyyaml
```

### Running the Script

Control the execution mode via `config.yaml`:

```yaml
training:
  mode: "new"      # Train from scratch
  # mode: "resume" # Load saved model and continue training
  # mode: "deploy" # Watch the trained agent play
```

Then run:

```bash
python training_script.py
```

---

## Configuration

All parameters are managed in [`config.yaml`](config.yaml). The config is organized into logical sections:

### Training Loop

| Parameter | Default | Description |
|---|---|---|
| `num_steps` | 2,500,000 | Total agent steps to train for (each step = 4 frames) |
| `target_reward` | 40 | Average reward for early stopping (per-life, not per-game) |
| `print_every` | 10,000 | Steps between console progress logs |
| `checkpoint_every` | 100,000 | Steps between model/plot checkpoints (0 to disable) |
| `plot_window` | 500 | Moving average window for reward curves and early stopping |

### Agent Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `optimizer` | adam | Optimizer type (`adam` or `rmsprop`) |
| `learning_rate` | 0.00025 | Optimizer learning rate |
| `gamma` | 0.99 | Discount factor for future rewards |
| `loss_function` | huber | Loss type (`huber` or `mse`) |
| `grad_clip_norm` | 1.0 | Maximum gradient norm for clipping |
| `clip_rewards` | true | Clip rewards to [-1, 1] for stable gradients |

### Epsilon-Greedy Exploration

| Parameter | Default | Description |
|---|---|---|
| `start` | 1.0 | Initial exploration rate (100% random) |
| `min` | 0.01 | Minimum exploration rate after decay completes |
| `decay_steps` | 1,000,000 | Steps for linear epsilon decay |

### Experience Replay Buffer

| Parameter | Default | Description |
|---|---|---|
| `capacity` | 1,000,000 | Maximum transitions stored (FIFO eviction) |
| `batch_size` | 32 | Mini-batch size for training |
| `learning_starts` | 50,000 | Warmup transitions before learning begins |

### Target Network

| Parameter | Default | Description |
|---|---|---|
| `update_freq` | 10,000 | Steps between target network weight copies |

### Other

| Parameter | Default | Description |
|---|---|---|
| `seed` | 42 | Random seed for reproducibility |

---

## References

- Mnih, V. et al. (2015). *Human-level control through deep reinforcement learning.* Nature, 518(7540), 529-533.
- van Hasselt, H. et al. (2016). *Deep Reinforcement Learning with Double Q-learning.* AAAI.
