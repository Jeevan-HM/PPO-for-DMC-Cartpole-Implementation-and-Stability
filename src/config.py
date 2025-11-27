from dataclasses import dataclass


@dataclass
class PPOConfig:
    seed: int = 0
    total_steps: int = 500_000
    steps_per_rollout: int = 2048
    gamma: float = 0.99
    lam: float = 0.95
    clip_ratio: float = 0.2
    pi_lr: float = 3e-4
    vf_lr: float = 1e-3
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    train_iters: int = 80
    batch_size: int = 64
    hidden_sizes: tuple = (64, 64)
