# Proximal Policy Optimization (PPO) for DMC Cartpole

This repository provides a robust, modular, and high-performance implementation of **Proximal Policy Optimization (PPO)**, tailored to solve the **DeepMind Control Suite (DMC)** `cartpole:balance` task.

The codebase is designed with research clarity and reproducibility in mind, featuring a clean separation of concerns between environment wrappers, algorithm logic, network architectures, and training loops.

## 🚀 Key Features

*   **Modular Architecture**: Clean separation of `env`, `models`, `ppo`, and `train` logic.
*   **Generalized Advantage Estimation (GAE)**: Implements GAE($\lambda$) for stable advantage calculation.
*   **Shared Backbone Network**: Uses a shared MLP encoder for both Actor and Critic heads to learn efficient state representations.
*   **Comprehensive Metrics**: Tracks and visualizes Policy Loss, Value Loss, Entropy, KL Divergence, Clip Fraction, and Explained Variance.
*   **Reproducibility**: Full seeding support for environments, numpy, and torch to ensure consistent results across runs.
*   **Visualization**: Automatic generation of training curves and video renderings of the agent before and after training.

## 🧠 Methodology

### Algorithm: PPO-Clip
We implement the **Clipped Surrogate Objective** variant of PPO, which constrains the policy update to prevent destructive large updates. The objective function is:

$$ L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t) \right] $$

Where:
*   $r_t(\theta)$ is the probability ratio $\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$.
*   $\hat{A}_t$ is the advantage estimate calculated via GAE.
*   $\epsilon$ is the clipping parameter (default: 0.2).

### Network Architecture
The agent uses a **Actor-Critic** architecture with a shared backbone:
*   **Input**: Flattened observation vector from `dm_control`.
*   **Backbone**: 2-layer MLP (64, 64) with ReLU activations.
*   **Actor Head**: Linear layer outputting the **mean** of a Gaussian distribution. The **log-standard deviation** is a separate learnable parameter (state-independent).
*   **Critic Head**: Linear layer outputting the scalar value estimate $V(s)$.

### Advantage Estimation
We use **Generalized Advantage Estimation (GAE)** to trade off bias and variance in the advantage estimates:
$$ \hat{A}_t^{GAE(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}^V $$
Where $\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$ is the TD error.

## 📂 Project Structure

```
.
├── main.py           # Entry point. Orchestrates setup, training, and plotting.
├── src/
│   ├── config.py     # PPOConfig dataclass. Centralized hyperparameters.
│   ├── env.py        # DMCEnvWrapper. Flattens dict obs to numpy arrays.
│   ├── models.py     # PyTorch ActorCritic module with shared backbone.
│   ├── ppo.py        # Core PPO logic: GAE calculation and update step.
│   ├── train.py      # Rollout collection and single-seed training loop.
│   └── utils.py      # Visualization tools (plots, video recording).
└── output/           # Generated artifacts (plots, videos).
```

## 🛠️ Dependencies

*   **Python 3.8+**
*   **PyTorch**: Deep learning framework.
*   **dm_control**: The physics-based reinforcement learning environment.
*   **NumPy**: Numerical operations.
*   **Matplotlib**: Plotting training metrics.
*   **ImageIO**: Rendering agent videos.

## ⚡ Usage

To run the full training pipeline across multiple seeds:

```bash
pip install -r requirements.txt

python main.py
```

### What happens when you run this?
1.  **Initialization**: Sets up output directories (`output/plots`, `output/videos`).
2.  **Baseline Recording**: Records a video of an untrained random agent.
3.  **Multi-Seed Training**: Trains the PPO agent on 3 distinct random seeds (0, 1, 2).
    *   Default: 500k steps per seed.
    *   Logs metrics every epoch.
4.  **Analysis**: Generates a suite of plots comparing performance across seeds.
5.  **Final Recording**: Records a video of the fully trained agent to demonstrate mastery.

## 📊 Results & Metrics

The training process tracks the following key metrics to diagnose agent performance:

*   **Episode Return**: Raw performance (higher is better).
*   **Value Loss**: MSE between predicted value and actual returns. Indicates how well the critic understands the state.
*   **Policy Entropy**: Measure of randomness. Should decrease over time but not collapse too early.
*   **Approx KL**: Kullback-Leibler divergence between old and new policies. Ensures updates aren't too large.
*   **Clip Fraction**: Percentage of updates that were clipped. High values indicate the learning rate might be too high.
*   **Explained Variance**: How much of the return variance is explained by the value function. Closer to 1.0 is better.

## 🔧 Configuration

Hyperparameters can be easily tuned in `src/config.py`:

```python
@dataclass
class PPOConfig:
    seed: int = 0
    total_steps: int = 500_000
    steps_per_rollout: int = 2048
    gamma: float = 0.99        # Discount factor
    lam: float = 0.95          # GAE lambda
    clip_ratio: float = 0.2    # PPO clip parameter
    pi_lr: float = 3e-4        # Policy learning rate
    vf_lr: float = 1e-3        # Value function learning rate
    # ... and more
```
