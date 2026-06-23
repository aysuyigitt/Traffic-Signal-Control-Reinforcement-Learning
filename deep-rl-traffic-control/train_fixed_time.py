import pygame
import matplotlib.pyplot as plt
import numpy as np

from traffic_env import TrafficEnv
import traffic_env_base as sim


env = TrafficEnv()

fps = 60
green_seconds = 4
yellow_seconds = 1.5

green_frames = int(fps * green_seconds)
yellow_frames = int(fps * yellow_seconds)

env.frames_per_step = green_frames
env.yellow_frames = yellow_frames
env.min_green_steps = 1

episodes = 300
max_steps = 40

episode_rewards = []
episode_waiting_times = []
episode_ambulance_waiting = []


def moving_average(data, window=5):
    return [
        np.mean(data[max(0, i - window + 1): i + 1])
        for i in range(len(data))
    ]


for episode in range(1, episodes + 1):

    state, _ = env.reset()

    for _ in range(20):
        sim.generate_vehicle_once()

    total_reward = 0.0

    print(f"\n===== Fixed-Time Episode {episode} Başladı =====")

    for step in range(1, max_steps + 1):

        # Sabit zamanlı trafik ışığı: 0 → 1 → 2 → 3
        action = (step - 1) % 4

        next_state, reward, terminated, truncated, _ = env.step(action)

        total_reward += reward
        state = next_state

        print(
            f"Step {step:>3} | "
            f"Fixed Action: {action} | "
            f"Green: {sim.currentGreen} | "
            f"Reward: {reward:>8.2f}"
        )

    episode_rewards.append(total_reward)
    episode_waiting_times.append(env.estimated_waiting_time)
    episode_ambulance_waiting.append(env.ambulance_wait_time)

    print(
        f"[Fixed Episode {episode:>3}/{episodes}] "
        f"Toplam Reward: {total_reward:>8.2f}"
    )


smoothed = moving_average(episode_rewards, window=5)

plt.figure(figsize=(8, 5))
plt.plot(episode_rewards, label="Fixed-Time Reward")
plt.xlabel("Episode")
plt.ylabel("Toplam Reward")
plt.title("Fixed-Time Ham Reward")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fixed_ham_reward.png", dpi=120)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(smoothed, label="Fixed-Time Moving Average")
plt.xlabel("Episode")
plt.ylabel("Ortalama Reward")
plt.title("Fixed-Time Reward Trendi")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fixed_reward_trendi.png", dpi=120)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(episode_waiting_times, label="Fixed-Time Waiting Time")
plt.xlabel("Episode")
plt.ylabel("Estimated Waiting Time")
plt.title("Fixed-Time Waiting Time")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fixed_waiting_time.png", dpi=120)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(episode_ambulance_waiting, label="Fixed-Time Ambulance Waiting Time")
plt.xlabel("Episode")
plt.ylabel("Ambulance Wait")
plt.title("Fixed-Time Ambulance Waiting Time")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fixed_ambulance_waiting_time.png", dpi=120)
plt.show()

pygame.quit()