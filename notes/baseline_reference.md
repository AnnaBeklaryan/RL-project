# Reference project for the report's baseline section

Repo: https://github.com/aaareeev/Reinforcement-Learning-Control-of-HalfCheetah-Using-Modern-Actor-Critic-Algorithms
(Group 1, American University of Armenia). Read on 2026-12-19; no code was copied.

Their setup: HalfCheetah-v5, SB3 2.3.0, SB3 default hyperparameters (their YAML configs are not
loaded by train.py), 1 seed, 300k steps, curves from Monitor training episodes (no separate eval).

Their reported greedy-eval returns after 300k steps (single run each):
SAC ~6023, TD3 ~4024, DDPG ~2838, PPO ~1171  ->  SAC > TD3 > DDPG > PPO

Differences in our project: 5 seeds (mean ± std), 1M steps, Zoo-tuned hyperparameters,
learning-rate sweep, deterministic eval every 10k steps on a separate env, no DDPG.
