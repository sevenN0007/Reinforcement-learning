# python train_reinforce.py --env CartPole-v1
# python train_reinforce.py --env PixelCopter

import argparse
from collections import deque

import numpy as np
import gym

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical


class Policy(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=16):
        super().__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, action_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.softmax(x, dim=1)

    def act(self, state, device):
        state = torch.from_numpy(state).float().unsqueeze(0).to(device)
        probs = self.forward(state)
        dist = Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)


def make_env(env_id: str, seed: int):
    """CartPole -> gym.make; PixelCopter -> локальне середовище з PixelcopterEnv.py"""
    if env_id.lower() in ("pixelcopter", "pixelcopterenv"):
        from PixelcopterEnv import make_env as make_pixel_env
        env = make_pixel_env(seed=seed)
        return env

    env = gym.make(env_id)
    try:
        env.reset(seed=seed)
    except Exception:
        pass
    return env


def reinforce(env, policy, optimizer, n_episodes, max_steps, gamma, print_every, device):
    scores_deque = deque(maxlen=100)
    scores = []

    for episode in range(1, n_episodes + 1):
        log_probs = []
        rewards = []

        state = env.reset()
        if isinstance(state, tuple):  # gymnasium-style (obs, info)
            state = state[0]

        for _ in range(max_steps):
            action, log_prob = policy.act(state, device)
            log_probs.append(log_prob)

            step_out = env.step(action)

            if len(step_out) == 4:
                state, reward, done, _ = step_out
            else:
                state, reward, terminated, truncated, _ = step_out
                done = terminated or truncated

            if isinstance(state, tuple):
                state = state[0]

            rewards.append(float(reward))
            if done:
                break

        episode_reward = float(np.sum(rewards))
        scores.append(episode_reward)
        scores_deque.append(episode_reward)

        # Discounted returns
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32).to(device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # Policy loss
        loss = []
        for log_prob, Gt in zip(log_probs, returns):
            loss.append(-log_prob * Gt)
        loss = torch.stack(loss).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if episode % print_every == 0:
            print(f"Епізод {episode}\tСередня винагорода (останні 100): {np.mean(scores_deque):.2f}")

    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="CartPole-v1",
                        help="CartPole-v1 або PixelCopter")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = make_env(args.env, seed=args.seed)

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    policy = Policy(state_size, action_size).to(device)

    # Налаштування під середовище 
    if args.env.lower() in ("pixelcopter", "pixelcopterenv"):
        n_episodes = 5000
        max_steps = 500
        gamma = 0.99
        lr = 1e-3
        print_every = 200
    else:
        n_episodes = 1000
        max_steps = 1000
        gamma = 1.0
        lr = 1e-2
        print_every = 100

    optimizer = optim.Adam(policy.parameters(), lr=lr)

    print(f"Середовище: {args.env}")
    print(f"Розмір стану: {state_size}, кількість дій: {action_size}")
    print(f"Параметри: episodes={n_episodes}, max_steps={max_steps}, gamma={gamma}, lr={lr}")

    reinforce(
        env=env,
        policy=policy,
        optimizer=optimizer,
        n_episodes=n_episodes,
        max_steps=max_steps,
        gamma=gamma,
        print_every=print_every,
        device=device,
    )

    out_name = f"reinforce_{args.env.replace('-', '_').replace(' ', '_')}.pt"
    torch.save(policy.state_dict(), out_name)
    print(f"Модель збережено: {out_name}")


if __name__ == "__main__":
    main()
