import numpy as np
import gymnasium as gym
import random
import imageio
import os
from tqdm import tqdm
import pickle
import matplotlib.pyplot as plt


# ---------------------- Допоміжні функції ---------------------- #

def initialize_q_table(state_space: int, action_space: int):
    """Q-таблиця розміру [кількість_станів × кількість_дій]."""
    return np.zeros((state_space, action_space))


def epsilon_greedy_policy(Qtable, state, epsilon):
    """ε-жадібна політика: explore або exploit."""
    if random.random() < epsilon:
        return random.randint(0, Qtable.shape[1] - 1)
    return int(np.argmax(Qtable[state]))


def train(
    n_training_episodes,
    min_epsilon,
    max_epsilon,
    decay_rate,
    env,
    max_steps,
    Qtable,
    learning_rate,
    gamma,
):
    """
    Q-learning навчання:
    epsilon = min + (max - min) * exp(-decay * episode)
    Q(s,a) ← Q(s,a) + lr [ r + gamma * max(Q(s',a')) - Q(s,a) ]
    """
    episode_rewards = []

    for episode in tqdm(range(n_training_episodes), desc="Навчання (Taxi-v3)"):
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)

        state, info = env.reset()
        total_reward = 0

        for step in range(max_steps):
            action = epsilon_greedy_policy(Qtable, state, epsilon)
            new_state, reward, terminated, truncated, info = env.step(action)

            # Bellman update
            Qtable[state][action] = Qtable[state][action] + learning_rate * (
                reward + gamma * np.max(Qtable[new_state]) - Qtable[state][action]
            )

            state = new_state
            total_reward += reward

            if terminated or truncated:
                break

        episode_rewards.append(total_reward)

    return Qtable, np.array(episode_rewards)


def evaluate_agent(env, Qtable, eval_seed, max_steps=99):
    """
    Оцінка на фіксованих seed (як у HF).
    Повертає середню винагороду та масив reward для кожного епізоду.
    """
    rewards = []

    for seed in eval_seed:
        state, info = env.reset(seed=seed)
        total_reward = 0

        for _ in range(max_steps):
            action = int(np.argmax(Qtable[state]))  # greedy policy
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break

        rewards.append(total_reward)

    rewards = np.array(rewards)
    return rewards.mean(), rewards.std(), rewards


def plot_rewards(episode_rewards, prefix="taxi"):
    # reward per episode
    plt.figure()
    plt.plot(episode_rewards)
    plt.xlabel("Епізод")
    plt.ylabel("Сумарна винагорода")
    plt.title("Taxi-v3: сумарна винагорода по епізодах")
    plt.grid(True)
    plt.savefig(f"{prefix}_reward_per_episode.png", dpi=150)

    # moving average (window=100)
    window = 100
    if len(episode_rewards) >= window:
        moving_avg = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")
        plt.figure()
        plt.plot(moving_avg)
        plt.xlabel("Епізод")
        plt.ylabel(f"Середня винагорода (вікно {window})")
        plt.title("Taxi-v3: ковзне середнє винагороди")
        plt.grid(True)
        plt.savefig(f"{prefix}_reward_moving_avg.png", dpi=150)


def record_gif(env, Qtable, gif_path, max_steps=99, duration=0.25):
    """Записує один greedy-епізод у GIF."""
    frames = []
    state, info = env.reset()

    for _ in range(max_steps):
        frames.append(env.render())
        action = int(np.argmax(Qtable[state]))
        state, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            frames.append(env.render())
            break

    os.makedirs(os.path.dirname(gif_path), exist_ok=True)
    imageio.mimsave(gif_path, frames, duration=duration)


# ---------------------- Основна програма ---------------------- #

if __name__ == "__main__":
    # Створюємо середовище
    env = gym.make("Taxi-v3")

    state_space = env.observation_space.n   # 500
    action_space = env.action_space.n       # 6
    print("Кількість станів: ", state_space)
    print("Кількість дій:", action_space)

    # Q-таблиця
    Qtable_taxi = initialize_q_table(state_space, action_space)
    print("Q-table shape:", Qtable_taxi.shape)

    # ---------------------- Гіперпараметри---------------------- #
    n_training_episodes = 25000
    learning_rate = 0.7

    n_eval_episodes = 100  

    eval_seed = [
        16, 54, 165, 177, 191, 191, 120, 80, 149, 178, 48, 38, 6, 125, 174, 73, 50,
        172, 100, 148, 146, 6, 25, 40, 68, 148, 49, 167, 9, 97, 164, 176, 61, 7,
        54, 55, 161, 131, 184, 51, 170, 12, 120, 113, 95, 126, 51, 98, 36, 135,
        54, 82, 45, 95, 89, 59, 95, 124, 9, 113, 58, 85, 51, 134, 121, 169, 105,
        21, 30, 11, 50, 65, 12, 43, 82, 145, 152, 97, 106, 55, 31, 85, 38, 112,
        102, 168, 123, 97, 21, 83, 158, 26, 80, 63, 5, 81, 32, 11, 28, 148
    ]

    max_steps = 99
    gamma = 0.95

    max_epsilon = 1.0
    min_epsilon = 0.05
    decay_rate = 0.005

    # ---------------------- Навчання ---------------------- #
    Qtable_taxi, episode_rewards = train(
        n_training_episodes=n_training_episodes,
        min_epsilon=min_epsilon,
        max_epsilon=max_epsilon,
        decay_rate=decay_rate,
        env=env,
        max_steps=max_steps,
        Qtable=Qtable_taxi,
        learning_rate=learning_rate,
        gamma=gamma
    )
    env.close()

    # Метрики
    avg_last_100 = episode_rewards[-100:].mean()
    print("Середня сумарна винагорода за останні 100 епізодів:", avg_last_100)

    # Графіки
    plot_rewards(episode_rewards, prefix="taxi")

    # Збереження Q-table
    with open("taxi_q_table.pkl", "wb") as f:
        pickle.dump(Qtable_taxi, f)
    print("Q-таблицю збережено: taxi_q_table.pkl")

    # ---------------------- Оцінка (eval_seed) ---------------------- #
    eval_env = gym.make("Taxi-v3")
    mean_r, std_r, eval_rewards = evaluate_agent(eval_env, Qtable_taxi, eval_seed, max_steps=max_steps)
    eval_env.close()
    print(f"Оцінка на eval_seed: mean_reward={mean_r:.3f}, std={std_r:.3f}")

    # ---------------------- GIF ---------------------- #
    gif_env = gym.make("Taxi-v3", render_mode="rgb_array")
    record_gif(gif_env, Qtable_taxi, gif_path=os.path.join("videos", "taxi_agent.gif"), max_steps=max_steps, duration=0.25)
    gif_env.close()
    print("GIF збережено: videos/taxi_agent.gif")

    # Друк фрагмента Q-таблиці
    print("Q-таблиця (перші 10 станів):")
    print(Qtable_taxi[:10])
