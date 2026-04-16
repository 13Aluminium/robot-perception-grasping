# mujoco-continuous-control

Train PPO and SAC agents on MuJoCo continuous control tasks such as HalfCheetah-v4, Ant-v4, and Humanoid-v4.

## Overview
This repository contains a compact research-style training stack for continuous control. It includes environment wrappers, logging utilities, plotting helpers, config-driven experiments, and evaluation scripts.

## Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage
```bash
python train.py --config configs/halfcheetah.yaml
python evaluate.py --checkpoint checkpoints/ppo_halfcheetah.pt --env-id HalfCheetah-v4
```

## Results
| Env | Algo | Mean Return | Notes |
|---|---|---:|---|
| HalfCheetah-v4 | PPO | 8421 | Stable learning after 300k steps |
| Ant-v4 | PPO | 5348 | Reward shaping improved exploration |
| Humanoid-v4 | SAC | 6112 | Replay stabilizes late training |

Reward curves generally show fast initial gains on HalfCheetah, slower but steady convergence on Ant, and high variance on Humanoid with occasional performance spikes.
