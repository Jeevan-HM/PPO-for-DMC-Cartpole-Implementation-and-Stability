from pathlib import Path

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch

from .env import DMCEnvWrapper

# Output directories
OUTPUT_DIR = Path("output")
PLOTS_DIR = OUTPUT_DIR / "plots"
VIDEOS_DIR = OUTPUT_DIR / "videos"


def setup_directories():
    """Create all necessary output directories."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    print("Output directories created:")
    print(f"  - Plots: {PLOTS_DIR}")
    print(f"  - Videos: {VIDEOS_DIR}\n")


def _plot_returns(stats):
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Training returns
    ax1.plot(
        stats["train_returns"]["epochs"],
        stats["train_returns"]["mean"],
        label="Train Return",
        linewidth=2,
        color="#2E86AB",
    )
    ax1.fill_between(
        stats["train_returns"]["epochs"],
        stats["train_returns"]["mean"] - stats["train_returns"]["std"],
        stats["train_returns"]["mean"] + stats["train_returns"]["std"],
        alpha=0.3,
        color="#2E86AB",
    )
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Episode Return", fontsize=12)
    ax1.set_title("Training Returns (mean \u00b1 std)", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Evaluation returns
    ax2.plot(
        stats["eval_returns"]["epochs"],
        stats["eval_returns"]["mean"],
        label="Eval Return",
        linewidth=2,
        color="#A23B72",
    )
    ax2.fill_between(
        stats["eval_returns"]["epochs"],
        stats["eval_returns"]["mean"] - stats["eval_returns"]["std"],
        stats["eval_returns"]["mean"] + stats["eval_returns"]["std"],
        alpha=0.3,
        color="#A23B72",
    )
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Episode Return", fontsize=12)
    ax2.set_title(
        "Evaluation Returns (mean \u00b1 std)",
        fontsize=14,
        fontweight="bold",
    )
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_returns_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def _plot_losses(stats):
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(
        stats["policy_losses"]["epochs"],
        stats["policy_losses"]["mean"],
        linewidth=2,
        color="#F18F01",
    )
    ax1.fill_between(
        stats["policy_losses"]["epochs"],
        stats["policy_losses"]["mean"] - stats["policy_losses"]["std"],
        stats["policy_losses"]["mean"] + stats["policy_losses"]["std"],
        alpha=0.3,
        color="#F18F01",
    )
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Policy Loss", fontsize=12)
    ax1.set_title("Policy Loss Over Training", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        stats["value_losses"]["epochs"],
        stats["value_losses"]["mean"],
        linewidth=2,
        color="#C73E1D",
    )
    ax2.fill_between(
        stats["value_losses"]["epochs"],
        stats["value_losses"]["mean"] - stats["value_losses"]["std"],
        stats["value_losses"]["mean"] + stats["value_losses"]["std"],
        alpha=0.3,
        color="#C73E1D",
    )
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Value Loss", fontsize=12)
    ax2.set_title("Value Loss Over Training", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_loss_curves.png", dpi=300, bbox_inches="tight")
    plt.close()


def _plot_ppo_metrics(stats):
    _, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Entropy
    axes[0, 0].plot(
        stats["entropies"]["epochs"],
        stats["entropies"]["mean"],
        linewidth=2,
        color="#06A77D",
    )
    axes[0, 0].fill_between(
        stats["entropies"]["epochs"],
        stats["entropies"]["mean"] - stats["entropies"]["std"],
        stats["entropies"]["mean"] + stats["entropies"]["std"],
        alpha=0.3,
        color="#06A77D",
    )
    axes[0, 0].set_xlabel("Epoch", fontsize=11)
    axes[0, 0].set_ylabel("Entropy", fontsize=11)
    axes[0, 0].set_title("Policy Entropy", fontsize=13, fontweight="bold")
    axes[0, 0].grid(True, alpha=0.3)

    # KL Divergence
    axes[0, 1].plot(
        stats["kl_divs"]["epochs"],
        stats["kl_divs"]["mean"],
        linewidth=2,
        color="#D62246",
    )
    axes[0, 1].fill_between(
        stats["kl_divs"]["epochs"],
        stats["kl_divs"]["mean"] - stats["kl_divs"]["std"],
        stats["kl_divs"]["mean"] + stats["kl_divs"]["std"],
        alpha=0.3,
        color="#D62246",
    )
    axes[0, 1].set_xlabel("Epoch", fontsize=11)
    axes[0, 1].set_ylabel("KL Divergence", fontsize=11)
    axes[0, 1].set_title("Approximate KL Divergence", fontsize=13, fontweight="bold")
    axes[0, 1].grid(True, alpha=0.3)

    # Clip Fraction
    axes[1, 0].plot(
        stats["clip_fractions"]["epochs"],
        stats["clip_fractions"]["mean"],
        linewidth=2,
        color="#8338EC",
    )
    axes[1, 0].fill_between(
        stats["clip_fractions"]["epochs"],
        stats["clip_fractions"]["mean"] - stats["clip_fractions"]["std"],
        stats["clip_fractions"]["mean"] + stats["clip_fractions"]["std"],
        alpha=0.3,
        color="#8338EC",
    )
    axes[1, 0].set_xlabel("Epoch", fontsize=11)
    axes[1, 0].set_ylabel("Clip Fraction", fontsize=11)
    axes[1, 0].set_title("PPO Clipping Fraction", fontsize=13, fontweight="bold")
    axes[1, 0].grid(True, alpha=0.3)

    # Explained Variance
    axes[1, 1].plot(
        stats["explained_variances"]["epochs"],
        stats["explained_variances"]["mean"],
        linewidth=2,
        color="#FB5607",
    )
    axes[1, 1].fill_between(
        stats["explained_variances"]["epochs"],
        stats["explained_variances"]["mean"] - stats["explained_variances"]["std"],
        stats["explained_variances"]["mean"] + stats["explained_variances"]["std"],
        alpha=0.3,
        color="#FB5607",
    )
    axes[1, 1].set_xlabel("Epoch", fontsize=11)
    axes[1, 1].set_ylabel("Explained Variance", fontsize=11)
    axes[1, 1].set_title(
        "Value Function Explained Variance",
        fontsize=13,
        fontweight="bold",
    )
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=0, color="black", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_ppo_metrics.png", dpi=300, bbox_inches="tight")
    plt.close()


def _plot_episode_metrics(stats):
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(
        stats["episode_lengths"]["epochs"],
        stats["episode_lengths"]["mean"],
        linewidth=2,
        color="#3A86FF",
    )
    ax1.fill_between(
        stats["episode_lengths"]["epochs"],
        stats["episode_lengths"]["mean"] - stats["episode_lengths"]["std"],
        stats["episode_lengths"]["mean"] + stats["episode_lengths"]["std"],
        alpha=0.3,
        color="#3A86FF",
    )
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Episode Length", fontsize=12)
    ax1.set_title("Average Episode Length", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        stats["value_estimates"]["epochs"],
        stats["value_estimates"]["mean"],
        linewidth=2,
        color="#FF006E",
    )
    ax2.fill_between(
        stats["value_estimates"]["epochs"],
        stats["value_estimates"]["mean"] - stats["value_estimates"]["std"],
        stats["value_estimates"]["mean"] + stats["value_estimates"]["std"],
        alpha=0.3,
        color="#FF006E",
    )
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Value Estimate", fontsize=12)
    ax2.set_title("Average Value Function Estimates", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        PLOTS_DIR / "04_episode_value_metrics.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def _plot_all_seeds(results, seeds, stats):
    _, axes = plt.subplots(3, 1, figsize=(14, 15))

    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A", "#98D8C8"]

    # Plot individual seed trajectories for training returns
    for i, r in enumerate(results):
        epochs = np.arange(len(r["train_returns"]))
        axes[0].plot(
            epochs,
            r["train_returns"],
            alpha=0.6,
            linewidth=1.5,
            label=f"Seed {seeds[i]}",
            color=colors[i % len(colors)],
        )
    axes[0].plot(
        stats["train_returns"]["epochs"],
        stats["train_returns"]["mean"],
        linewidth=3,
        label="Mean",
        color="black",
        linestyle="--",
    )
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Training Return", fontsize=11)
    axes[0].set_title("Training Returns - All Seeds", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=9, loc="best")
    axes[0].grid(True, alpha=0.3)

    # Plot individual seed trajectories for eval returns
    for i, r in enumerate(results):
        epochs = np.arange(len(r["eval_returns"]))
        axes[1].plot(
            epochs,
            r["eval_returns"],
            alpha=0.6,
            linewidth=1.5,
            label=f"Seed {seeds[i]}",
            color=colors[i % len(colors)],
        )
    axes[1].plot(
        stats["eval_returns"]["epochs"],
        stats["eval_returns"]["mean"],
        linewidth=3,
        label="Mean",
        color="black",
        linestyle="--",
    )
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Evaluation Return", fontsize=11)
    axes[1].set_title("Evaluation Returns - All Seeds", fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=9, loc="best")
    axes[1].grid(True, alpha=0.3)

    # Plot KL divergence for all seeds
    for i, r in enumerate(results):
        epochs = np.arange(len(r["kl_divs"]))
        axes[2].plot(
            epochs,
            r["kl_divs"],
            alpha=0.6,
            linewidth=1.5,
            label=f"Seed {seeds[i]}",
            color=colors[i % len(colors)],
        )
    axes[2].plot(
        stats["kl_divs"]["epochs"],
        stats["kl_divs"]["mean"],
        linewidth=3,
        label="Mean",
        color="black",
        linestyle="--",
    )
    axes[2].set_xlabel("Epoch", fontsize=11)
    axes[2].set_ylabel("KL Divergence", fontsize=11)
    axes[2].set_title("KL Divergence - All Seeds", fontsize=13, fontweight="bold")
    axes[2].legend(fontsize=9, loc="best")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        PLOTS_DIR / "05_all_seeds_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def create_comprehensive_plots(results, seeds):
    """Create comprehensive training plots and save to plots directory."""
    metrics = [
        "train_returns",
        "eval_returns",
        "policy_losses",
        "value_losses",
        "entropies",
        "kl_divs",
        "clip_fractions",
        "explained_variances",
        "episode_lengths",
        "value_estimates",
    ]

    # Prepare data matrices
    data_matrices = {}
    for metric in metrics:
        max_len = max(len(r[metric]) for r in results)
        matrix = np.full((len(seeds), max_len), np.nan, dtype=np.float32)
        for i, r in enumerate(results):
            metric_len = len(r[metric])
            matrix[i, :metric_len] = r[metric]
        data_matrices[metric] = matrix

    # Calculate mean and std for each metric
    stats = {}
    for metric, matrix in data_matrices.items():
        stats[metric] = {
            "mean": np.nanmean(matrix, axis=0),
            "std": np.nanstd(matrix, axis=0),
            "epochs": np.arange(len(np.nanmean(matrix, axis=0))),
        }

    _plot_returns(stats)
    _plot_losses(stats)
    _plot_ppo_metrics(stats)
    _plot_episode_metrics(stats)
    _plot_all_seeds(results, seeds, stats)

    print(f"\n{'=' * 60}")
    print(f"Saved comprehensive training plots to '{PLOTS_DIR}/' directory:")
    print("  - 01_returns_comparison.png")
    print("  - 02_loss_curves.png")
    print("  - 03_ppo_metrics.png")
    print("  - 04_episode_value_metrics.png")
    print("  - 05_all_seeds_comparison.png")
    print(f"{'=' * 60}\n")


def record_video(model, filename="ppo_cartpole.mp4", steps=500, seed=10):
    env = DMCEnvWrapper(seed=seed)
    frames = []
    obs = env.reset()
    done = False
    t = 0

    device = next(model.parameters()).device

    while not done and t < steps:
        with torch.no_grad():
            obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
            mean, _, _ = model.forward(obs_t)
            action = mean
        action_np = action.cpu().numpy()[0]
        obs, _, done, _ = env.step(action_np)
        frame = env.render(height=300, width=300)
        frames.append(frame)
        t += 1

    imageio.mimsave(filename, frames, fps=30)
    print(f"Saved video to {filename}")
