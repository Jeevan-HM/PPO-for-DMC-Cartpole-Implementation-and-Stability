import torch
from src.utils import (
    VIDEOS_DIR,
    create_comprehensive_plots,
    record_video,
    setup_directories,
)

from src.config import PPOConfig
from src.env import DMCEnvWrapper
from src.models import ActorCritic
from src.train import train_single_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    # Setup output directories
    setup_directories()

    seeds = [0, 1, 2]

    # Use a real env to get obs/act dimensions for the untrained policy
    temp_env = DMCEnvWrapper(seed=10)
    obs_dim, act_dim = temp_env.obs_dim, temp_env.act_dim

    # Record video BEFORE training (untrained policy)
    print("Recording video of untrained policy...")
    untrained_model = ActorCritic(obs_dim, act_dim).to(device)
    record_video(
        untrained_model,
        filename=f"{VIDEOS_DIR}/ppo_cartpole_before_training.mp4",
        steps=500,
        seed=10,
    )

    results = []
    models = []
    for s in seeds:
        config = PPOConfig(seed=s)
        res, model = train_single_seed(config)
        results.append(res)
        models.append(model)

    # Create comprehensive training plots
    create_comprehensive_plots(results, seeds)

    # Record video AFTER training (trained model, last seed)
    print("Recording video of trained policy...")
    record_video(
        models[-1],
        filename=f"{VIDEOS_DIR}/ppo_cartpole_after_training.mp4",
        steps=500,
        seed=10,
    )


if __name__ == "__main__":
    main()
