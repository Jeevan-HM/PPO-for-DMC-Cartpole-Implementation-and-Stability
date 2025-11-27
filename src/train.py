import numpy as np
import torch
from torch import optim

from .config import PPOConfig
from .env import DMCEnvWrapper
from .models import ActorCritic
from .ppo import compute_returns_advantages, ppo_update

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_policy(model, eval_seed=10, episodes=5):
    env = DMCEnvWrapper(seed=eval_seed)
    returns = []
    for _ in range(episodes):
        obs = env.reset()  # same env RNG, but reset without reseeding each episode
        done = False
        ep_ret = 0.0
        while not done:
            obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
            with torch.no_grad():
                mean, _, _ = model.forward(obs_t)
                action = mean  # deterministic: mean of Gaussian
            action_np = action.cpu().numpy()[0]
            obs, reward, done, _ = env.step(action_np)
            ep_ret += reward
        returns.append(ep_ret)
    return float(np.mean(returns))


def collect_rollout(env, model, obs, current_horizon):
    obs_dim = env.obs_dim
    act_dim = env.act_dim

    obs_buf = np.zeros((current_horizon, obs_dim), dtype=np.float32)
    act_buf = np.zeros((current_horizon, act_dim), dtype=np.float32)
    logp_buf = np.zeros(current_horizon, dtype=np.float32)
    rew_buf = np.zeros(current_horizon, dtype=np.float32)
    val_buf = np.zeros(current_horizon + 1, dtype=np.float32)
    done_buf = np.zeros(current_horizon, dtype=np.float32)

    ep_returns = []
    ep_lens = []

    ep_return = 0.0
    ep_len = 0

    for t in range(current_horizon):
        obs_buf[t] = obs
        action, logp, value = model.act(obs[None, :])
        action = action[0]
        logp = logp[0]
        value = value[0]

        act_buf[t] = action
        logp_buf[t] = logp
        val_buf[t] = value

        next_obs, reward, done, _ = env.step(action)
        rew_buf[t] = reward
        done_buf[t] = float(done)

        ep_return += reward
        ep_len += 1

        obs = next_obs

        if done:
            ep_returns.append(ep_return)
            ep_lens.append(ep_len)
            ep_return = 0.0
            ep_len = 0
            obs = env.reset()

    # bootstrap value for final state
    with torch.no_grad():
        _, _, last_v = model.forward(
            torch.as_tensor(obs[None, :], dtype=torch.float32, device=device),
        )
    val_buf[-1] = last_v.cpu().numpy()[0]

    return (
        obs_buf,
        act_buf,
        logp_buf,
        rew_buf,
        val_buf,
        done_buf,
        ep_returns,
        ep_lens,
        obs,
    )


def train_single_seed(config: PPOConfig):
    # We still need to set global seed for some libraries if they use it,
    # but we use rng for our own random numbers if needed.
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    env = DMCEnvWrapper(seed=config.seed)
    obs_dim = env.obs_dim
    act_dim = env.act_dim

    model = ActorCritic(obs_dim, act_dim, hidden_sizes=config.hidden_sizes).to(device)
    optimizer = optim.Adam(
        [
            {"params": model.shared.parameters(), "lr": config.pi_lr},
            {"params": model.mean_head.parameters(), "lr": config.pi_lr},
            {"params": model.log_std, "lr": config.pi_lr},
            {"params": model.v_head.parameters(), "lr": config.vf_lr},
        ],
    )

    obs = env.reset()

    # per-epoch averages
    train_epoch_returns = []
    eval_epoch_returns = []

    # Additional comprehensive tracking
    epoch_policy_losses = []
    epoch_value_losses = []
    epoch_entropies = []
    epoch_kl_divs = []
    epoch_clip_fractions = []
    epoch_explained_variances = []
    epoch_episode_lengths = []
    epoch_value_estimates = []

    steps_collected = 0
    epoch = 0

    while steps_collected < config.total_steps:
        current_horizon = min(
            config.steps_per_rollout, config.total_steps - steps_collected
        )

        (
            obs_buf,
            act_buf,
            logp_buf,
            rew_buf,
            val_buf,
            done_buf,
            ep_returns_this_epoch,
            ep_lens_this_epoch,
            obs,
        ) = collect_rollout(env, model, obs, current_horizon)

        adv_buf, ret_buf = compute_returns_advantages(
            rew_buf,
            done_buf,
            val_buf,
            gamma=config.gamma,
            lam=config.lam,
        )

        # Calculate explained variance
        val_pred = val_buf[:-1]
        explained_var = 1 - np.var(ret_buf - val_pred) / (np.var(ret_buf) + 1e-8)

        update_metrics = ppo_update(
            model,
            optimizer,
            obs_buf,
            act_buf,
            logp_buf,
            adv_buf,
            ret_buf,
            config,
        )

        steps_collected += current_horizon
        epoch += 1

        # average training return and episode length for this epoch
        if ep_returns_this_epoch:
            train_epoch_mean = float(np.mean(ep_returns_this_epoch))
            mean_ep_len = float(np.mean(ep_lens_this_epoch))
        else:
            train_epoch_mean = float("nan")
            mean_ep_len = 0.0

        train_epoch_returns.append(train_epoch_mean)

        # Track comprehensive metrics
        epoch_policy_losses.append(update_metrics["policy_loss"])
        epoch_value_losses.append(update_metrics["value_loss"])
        epoch_entropies.append(update_metrics["entropy"])
        epoch_kl_divs.append(update_metrics["kl_div"])
        epoch_clip_fractions.append(update_metrics["clip_fraction"])
        epoch_explained_variances.append(explained_var)
        epoch_episode_lengths.append(mean_ep_len)
        epoch_value_estimates.append(np.mean(val_buf[:-1]))

        # evaluate on seed 10
        eval_return = evaluate_policy(model, eval_seed=10)
        eval_epoch_returns.append(eval_return)

        print(
            f"Seed {config.seed} | Epoch {epoch} | Steps {steps_collected} "
            f"| TrainEpRet {train_epoch_mean:.1f} "
            f"| EvalRet {eval_return:.1f} "
            f"| KL {update_metrics['kl_div']:.4f}",
        )

    return {
        "train_returns": np.array(train_epoch_returns, dtype=np.float32),
        "eval_returns": np.array(eval_epoch_returns, dtype=np.float32),
        "policy_losses": np.array(epoch_policy_losses, dtype=np.float32),
        "value_losses": np.array(epoch_value_losses, dtype=np.float32),
        "entropies": np.array(epoch_entropies, dtype=np.float32),
        "kl_divs": np.array(epoch_kl_divs, dtype=np.float32),
        "clip_fractions": np.array(epoch_clip_fractions, dtype=np.float32),
        "explained_variances": np.array(epoch_explained_variances, dtype=np.float32),
        "episode_lengths": np.array(epoch_episode_lengths, dtype=np.float32),
        "value_estimates": np.array(epoch_value_estimates, dtype=np.float32),
    }, model
