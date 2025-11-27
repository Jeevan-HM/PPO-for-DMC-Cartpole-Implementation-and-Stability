import torch
from torch import nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_sizes=(64, 64)):
        super().__init__()
        layers = []
        last = obs_dim
        for h in hidden_sizes:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        self.shared = nn.Sequential(*layers)
        self.mean_head = nn.Linear(last, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.v_head = nn.Linear(last, 1)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, obs):
        x = self.shared(obs)
        mean = self.mean_head(x)
        std = self.log_std.exp().expand_as(mean)
        v = self.v_head(x).squeeze(-1)
        return mean, std, v

    def act(self, obs):
        """
        Sample an action for interaction with the environment.

        We don't need gradients here, so we wrap in torch.no_grad() to
        avoid building computation graphs unnecessarily.
        """
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            mean, std, v = self.forward(obs)
            dist = Normal(mean, std)
            action = dist.sample()
            logp = dist.log_prob(action).sum(-1)

        return (
            action.cpu().numpy(),
            logp.cpu().numpy(),
            v.cpu().numpy(),
        )

    def evaluate_actions(self, obs, actions):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        mean, std, v = self.forward(obs)
        dist = Normal(mean, std)
        logp = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1)
        return logp, entropy, v
