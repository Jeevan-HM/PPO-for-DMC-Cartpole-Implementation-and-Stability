import numpy as np
import torch
from torch import nn

from .config import PPOConfig


def compute_returns_advantages(rewards, dones, values, gamma=0.99, lam=0.95):
    """
    Compute Generalized Advantage Estimation (GAE).

    Args:
        rewards: (T,) array of rewards
        dones:   (T,) array of done signals
        values:  (T+1,) bootstrap value for last state
        gamma:   Discount factor
        lam:     GAE lambda parameter

    Returns:
        advantages: (T,) array of advantages
        returns:    (T,) array of returns

    """
    advantages = np.zeros_like(rewards)
    lastgaelam = 0.0
    for t in reversed(range(len(rewards))):
        nextnonterminal = 1.0 - dones[t]
        nextvalue = values[t + 1]
        delta = rewards[t] + gamma * nextvalue * nextnonterminal - values[t]
        advantages[t] = lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
    returns = advantages + values[:-1]
    return advantages, returns


def ppo_update(
    model,
    optimizer,
    obs_buf,
    act_buf,
    logp_old_buf,
    adv_buf,
    ret_buf,
    config: PPOConfig,
):
    device = model.device
    obs_buf = torch.as_tensor(obs_buf, dtype=torch.float32, device=device)
    act_buf = torch.as_tensor(act_buf, dtype=torch.float32, device=device)
    logp_old_buf = torch.as_tensor(logp_old_buf, dtype=torch.float32, device=device)
    adv_buf = torch.as_tensor(adv_buf, dtype=torch.float32, device=device)
    ret_buf = torch.as_tensor(ret_buf, dtype=torch.float32, device=device)

    adv_buf_normalized = (adv_buf - adv_buf.mean()) / (adv_buf.std() + 1e-8)

    dataset_size = len(obs_buf)
    idxs = np.arange(dataset_size)
    rng = np.random.default_rng()

    # Track metrics across all updates
    policy_losses = []
    value_losses = []
    entropies = []
    kl_divs = []
    clip_fractions = []

    for _ in range(config.train_iters):
        rng.shuffle(idxs)
        for start in range(0, dataset_size, config.batch_size):
            end = start + config.batch_size
            mb_idx = idxs[start:end]

            logp, entropy, v = model.evaluate_actions(obs_buf[mb_idx], act_buf[mb_idx])

            ratio = (logp - logp_old_buf[mb_idx]).exp()
            surr1 = ratio * adv_buf_normalized[mb_idx]
            surr2 = (
                torch.clamp(ratio, 1 - config.clip_ratio, 1 + config.clip_ratio)
                * adv_buf_normalized[mb_idx]
            )
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = ((ret_buf[mb_idx] - v) ** 2).mean()
            entropy_loss = -entropy.mean()

            loss = (
                policy_loss
                + config.vf_coef * value_loss
                + config.ent_coef * entropy_loss
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            # Track metrics
            with torch.no_grad():
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.mean().item())
                kl_divs.append(((logp - logp_old_buf[mb_idx]) ** 2).mean().item() * 0.5)
                clip_fractions.append(
                    ((ratio - 1.0).abs() > config.clip_ratio).float().mean().item(),
                )

    # Return average metrics
    return {
        "policy_loss": np.mean(policy_losses),
        "value_loss": np.mean(value_losses),
        "entropy": np.mean(entropies),
        "kl_div": np.mean(kl_divs),
        "clip_fraction": np.mean(clip_fractions),
    }
