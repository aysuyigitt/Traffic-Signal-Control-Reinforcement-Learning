import pygame
import torch
import matplotlib.pyplot as plt
import numpy as np

from traffic_env import TrafficEnv
from dqn_agent import DQNAgent
import traffic_env_base as sim


env = TrafficEnv()

state_size = env.observation_space.shape[0]
action_size = env.action_space.n

agent = DQNAgent(state_size, action_size)

fps = 60
green_seconds = 4
yellow_seconds = 1.5

green_frames = int(fps * green_seconds)
yellow_frames = int(fps * yellow_seconds)

env.frames_per_step = green_frames
env.yellow_frames = yellow_frames
env.min_green_steps = 2

episodes = 300
max_steps = 40
batch_size = 32

episode_rewards = []
episode_epsilons = []
episode_waiting_times = []
episode_ambulance_waiting = []


def moving_average(data, window=5):
    return [np.mean(data[max(0, i - window + 1): i + 1]) for i in range(len(data))]


print("=" * 60)
print("  DQN Trafik Işığı Kontrol — Eğitim")
print("=" * 60)
print(f"  State boyutu  : {state_size}")
print(f"  Action sayısı : {action_size}  (0=East 1=South 2=West 3=North)")
print(f"  Episode       : {episodes}  |  Max adım: {max_steps}")
print(f"  Batch size    : {batch_size}")
print("=" * 60)


for episode in range(1, episodes + 1):
    state, _ = env.reset()

    for _ in range(20):
        sim.generate_vehicle_once()

    total_reward = 0.0
    step_rewards = []

    print(f"\n===== Episode {episode} Başladı =====")

    for step in range(1, max_steps + 1):

        action = agent.act(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        agent.remember(state, action, reward, next_state, done)

        if len(agent.memory) >= batch_size:
            agent.replay(batch_size)

        state = next_state
        total_reward += reward
        step_rewards.append(reward)

        print(
            f"Step {step:>3} | "
            f"Action: {action} | "
            f"Green: {sim.currentGreen} | "
            f"Reward: {reward:>7.2f} | "
            f"Epsilon: {agent.epsilon:.3f} | "
            f"Memory: {len(agent.memory)}"
        )

        if done:
            break

    # Epsilon artık her step'te değil, episode sonunda 1 kere azaltılır.
    agent.update_epsilon()

    episode_rewards.append(total_reward)
    episode_epsilons.append(agent.epsilon)
    episode_waiting_times.append(env.estimated_waiting_time)
    episode_ambulance_waiting.append(env.ambulance_wait_time)

    print(
        f"[Episode {episode:>3}/{episodes}] "
        f"Toplam: {total_reward:>9.2f} | "
        f"Epsilon: {agent.epsilon:.3f} | "
    )


print("\n" + "=" * 60)
print("  Eğitim tamamlandı.")

model_path = "dqn_traffic_model.pth"
torch.save(agent.model.state_dict(), model_path)
print(f"  Model kaydedildi: {model_path}")
print("=" * 60)


smoothed = moving_average(episode_rewards, window=5)

plt.figure(figsize=(8, 5))
plt.plot(episode_rewards, color='steelblue', alpha=0.8, label='Episode Reward')
plt.xlabel("Episode")
plt.ylabel("Toplam Reward")
plt.title("Ham Reward")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ham_reward.png", dpi=120)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(smoothed, color='darkorange', label='Hareketli Ortalama (5)')
plt.xlabel("Episode")
plt.ylabel("Ortalama Reward")
plt.title("Reward Trendi")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("reward_trendi.png", dpi=120)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(episode_epsilons, color='green', label='Epsilon')
plt.xlabel("Episode")
plt.ylabel("Epsilon")
plt.title("Epsilon Azalması")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("epsilon_azalmasi.png", dpi=120)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(episode_waiting_times, color='purple', label='Waiting Time')
plt.xlabel("Episode")
plt.ylabel("Estimated Waiting Time")
plt.title("Waiting Time")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("waiting_time.png", dpi=120)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(episode_ambulance_waiting, color='red', label='Ambulance Waiting Time')
plt.xlabel("Episode")
plt.ylabel("Ambulance Wait")
plt.title("Ambulance Waiting Time")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ambulance_waiting_time.png", dpi=120)
plt.show()

pygame.quit()