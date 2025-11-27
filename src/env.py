import numpy as np
from dm_control import suite


class DMCEnvWrapper:
    """
    Minimal wrapper to make dm_control's cartpole/balance task look like a Gym env.
    """

    def __init__(self, seed=0):
        self.domain_name = "cartpole"
        self.task_name = "balance"
        self._seed = seed
        self._rng = np.random.RandomState(seed)
        self._env = suite.load(
            domain_name=self.domain_name,
            task_name=self.task_name,
            task_kwargs={"random": self._rng},
        )
        self._time_step = None

        ts = self._env.reset()
        self.obs_dim = self._flatten_obs(ts.observation).shape[0]

        action_spec = self._env.action_spec()
        self.act_dim = action_spec.shape[0]
        self.act_low = action_spec.minimum
        self.act_high = action_spec.maximum

    def _flatten_obs(self, obs_dict):
        """
        Flatten a dm_control observation dict into a 1D numpy array.

        We sort keys to make the ordering deterministic and robust to
        potential changes in dict insertion order.
        """
        keys = sorted(obs_dict.keys())
        return np.concatenate([obs_dict[k].ravel() for k in keys])

    def reset(self, seed=None):
        """
        Reset the environment.

        If `seed` is provided, we recreate the underlying dm_control env with
        a new RandomState. Otherwise we just reset the existing env.
        """
        if seed is not None:
            self._seed = seed
            self._rng = np.random.RandomState(seed)
            self._env = suite.load(
                domain_name=self.domain_name,
                task_name=self.task_name,
                task_kwargs={"random": self._rng},
            )
        self._time_step = self._env.reset()
        return self._flatten_obs(self._time_step.observation)

    def step(self, action):
        action = np.clip(action, self.act_low, self.act_high)
        self._time_step = self._env.step(action)
        obs = self._flatten_obs(self._time_step.observation)
        reward = (
            float(self._time_step.reward) if self._time_step.reward is not None else 0.0
        )
        done = self._time_step.last()
        info = {}
        return obs, reward, done, info

    def render(self, height=300, width=300, camera_id=0):
        """Return an RGB frame as a numpy array."""
        return self._env.physics.render(height=height, width=width, camera_id=camera_id)
