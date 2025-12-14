import numpy as np
import gymnasium as gym
import random
import imageio
import os
from tqdm import tqdm
import pickle
import matplotlib.pyplot as plt


# ----------------------  Створюємо середовище ---------------------- #

env = gym.make(
    "FrozenLake-v1",
    map_name="4x4",
    is_slippery=True,
)

n_states = env.observation_space.n   
n_actions = env.action_space.n       

print("Кількість станів:", n_states)
print("Кількість дій:", n_actions)


# ---------------------- Q-learning: ініціалізація ---------------------- #

Q = np.zeros((n_states, n_actions))

num_episodes = 10000     # кількість епізодів для навчання
max_steps = 100          # максимум кроків в одному епізоді

alpha = 0.7           # швидкість навчання (learning rate)
gamma = 0.95             # коефіцієнт дисконтування
epsilon_start = 1.0      # початковий ε для ε-жадібної політики
epsilon_min = 0.01       # мінімальне ε
epsilon_decay = 0.9995   # множник зменшення ε

episode_rewards = []     # сумарна винагорода в кожному епізоді

epsilon = epsilon_start

# ----------------------  Навчання агента ---------------------- #

for episode in tqdm(range(num_episodes), desc="Навчання"):
    state, info = env.reset()
    total_reward = 0

    for step in range(max_steps):
        # ε-жадібний вибір дії
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[state, :])

        next_state, reward, terminated, truncated, info = env.step(action)

        # Оновлення Q-таблиці (правило Q-learning)
        best_next_action = np.max(Q[next_state, :])
        Q[state, action] += alpha * (reward + gamma * best_next_action - Q[state, action])

        state = next_state
        total_reward += reward

        if terminated or truncated:
            break

    episode_rewards.append(total_reward)

    # Плавне зменшення ε
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

env.close()

episode_rewards = np.array(episode_rewards)
avg_last_100 = np.mean(episode_rewards[-100:])
print("Середня винагорода за останні 100 епізодів:", avg_last_100)


# ---------------------- Графіки навчання ---------------------- #

# 1) Винагорода по епізодах
plt.figure()
plt.plot(episode_rewards)
plt.xlabel("Епізод")
plt.ylabel("Сумарна винагорода")
plt.title("FrozenLake: винагорода по епізодах")
plt.grid(True)
plt.savefig("reward_per_episode.png", dpi=150)

# 2) Ковзне середнє (по 100 епізодах)
window = 100
if len(episode_rewards) >= window:
    moving_avg = np.convolve(
        episode_rewards,
        np.ones(window) / window,
        mode="valid"
    )
    plt.figure()
    plt.plot(moving_avg)
    plt.xlabel("Епізод")
    plt.ylabel(f"Середня винагорода (вікно {window})")
    plt.title("FrozenLake: ковзне середнє винагороди")
    plt.grid(True)
    plt.savefig("reward_moving_avg.png", dpi=150)


# ---------------------- Оцінка навченого агента ---------------------- #

def evaluate_policy(env, Q, n_eval_episodes=100):
    successes = 0
    for _ in range(n_eval_episodes):
        state, info = env.reset()
        done = False
        while not done:
            action = np.argmax(Q[state, :])  # діємо жадібно
            next_state, reward, terminated, truncated, info = env.step(action)
            state = next_state
            if terminated or truncated:
                done = True
                if reward == 1:
                    successes += 1
    return successes / n_eval_episodes


gym_m = gym.make(
    "FrozenLake-v1",
    map_name="4x4",
    is_slippery=True,
    render_mode="rgb_array", 
    success_rate=1.0/3.0,
    reward_schedule=(1, 0, 0),
)

eval_env = gym_m

success_rate = evaluate_policy(eval_env, Q, n_eval_episodes=200)
eval_env.close()

print(f"Ймовірність успішного проходження (оцінка): {success_rate * 100:.2f}%")


# ---------------------- Збереження / завантаження Q-таблиці ---------------------- #

with open("frozenlake_q_table.pkl", "wb") as f:
    pickle.dump(Q, f)

with open("frozenlake_q_table.pkl", "rb") as f:
    Q_loaded = pickle.load(f)

print("Q-таблиця (фрагмент):")
print(Q_loaded)


# ---------------------- Запис GIF з епізодом ---------------------- #

gif_env = gym_m

frames = []
state, info = gif_env.reset()
done = False

for step in range(max_steps):
    action = np.argmax(Q_loaded[state, :])
    frame = gif_env.render()
    frames.append(frame)

    next_state, reward, terminated, truncated, info = gif_env.step(action)
    state = next_state

    if terminated or truncated:
        frames.append(gif_env.render())
        break

gif_env.close()

os.makedirs("videos", exist_ok=True)
gif_path = os.path.join("videos", "frozenlake_agent.gif")
imageio.mimsave(gif_path, frames, duration=0.3)

print("GIF збережено у файлі:", gif_path)
