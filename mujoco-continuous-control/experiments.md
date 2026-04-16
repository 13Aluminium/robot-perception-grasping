# Experiments

## Run 1: HalfCheetah PPO baseline
- lr=3e-4, rollout=1024, hidden=256
- Observation: fast learning, little instability.
- Worked: reward scaling at 1.0.
- Did not work: smaller minibatches increased variance.

## Run 2: Ant PPO with shaping
- lr=3e-4, reward_scale=1.1
- Observation: exploration improved, but occasional collapse.
- Worked: GAE smoothing.
- Did not work: aggressive clipping.

## Run 3: Humanoid SAC-inspired replay ablation
- PPO backbone with replay diagnostic buffer
- Observation: useful for off-policy diagnostics, not directly used in PPO loss.
- Worked: larger rollout windows.
- Did not work: small hidden layers.
