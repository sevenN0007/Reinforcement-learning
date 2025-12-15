import gym
from gym import spaces
import numpy as np


class PixelCopterEnv(gym.Env):
    """
    Спрощене PixelCopter середовище (без графіки),
    аналог Pixelcopter-PLE-v0 з HuggingFace
    """

    def __init__(self, seed=None):
        super().__init__()

        self.action_space = spaces.Discrete(2)

        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        self.gravity = -0.02
        self.thrust = 0.05
        self.max_steps = 500

        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.y = 0.0
        self.v = 0.0
        self.t = 0

        obs = np.array([self.y, self.v], dtype=np.float32)
        return obs  # gym old API

    def step(self, action):
        if action == 1:
            self.v += self.thrust

        self.v += self.gravity
        self.y += self.v
        self.t += 1

        done = (abs(self.y) > 1.0) or (self.t >= self.max_steps)
        reward = 1.0 if not done else 0.0

        obs = np.array([self.y, self.v], dtype=np.float32)
        info = {}
        return obs, reward, done, info  # gym old API


def make_env(seed=None):
    return PixelCopterEnv(seed=seed)
