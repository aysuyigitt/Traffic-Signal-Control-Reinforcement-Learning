from traffic_env import TrafficEnv
from ppo_agent import PPOAgent
import traffic_env_base as sim
import matplotlib.pyplot as plt
import torch
import numpy as np


env = TrafficEnv()

# DQN ile aynı simülasyon zaman ayarları


state_size = env.observation_space.shape[0]
action_size = env.action_space.n

agent = PPOAgent(state_size, action_size)

episodes = 300
max_steps = 40

episode_rewards = []
episode_waiting_times = []
episode_ambulance_waiting = []


def moving_average(data, window=5):
    return [np.mean(data[max(0, i - window + 1): i + 1]) for i in range(len(data))]


for episode in range(1, episodes + 1):

    state, _ = env.reset()

    for _ in range(20):
        sim.generate_vehicle_once()

    total_reward = 0.0

    print(f"\n===== PPO Episode {episode} Başladı =====")

    for step in range(1, max_steps + 1):

        action = agent.act(state)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        agent.remember(reward, done)

        state = next_state
        total_reward += reward

        print(
            f"Step {step:>3} | "
            f"Action: {action} | "
            f"Green: {sim.currentGreen} | "
            f"Reward: {reward:>8.2f}"
        )

        if done:
            break

    agent.update()

    episode_rewards.append(total_reward)
    episode_waiting_times.append(env.estimated_waiting_time)
    episode_ambulance_waiting.append(env.ambulance_wait_time)

    print(
        f"[PPO Episode {episode:>3}/{episodes}] "
        f"Toplam Reward: {total_reward:>8.2f}"
    )


torch.save(agent.policy.state_dict(), "ppo_model.pth")

smoothed = moving_average(episode_rewards, window=5)

plt.figure(figsize=(8, 5))
plt.plot(episode_rewards)
plt.title("PPO Ham Reward")
plt.xlabel("Episode")
plt.ylabel("Toplam Reward")
plt.grid(True)
plt.savefig("ppo_ham_reward.png", dpi=120)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(smoothed)
plt.title("PPO Reward Trendi")
plt.xlabel("Episode")
plt.ylabel("Ortalama Reward")
plt.grid(True)
plt.savefig("ppo_reward_trendi.png", dpi=120)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(episode_waiting_times)
plt.title("PPO Waiting Time")
plt.xlabel("Episode")
plt.ylabel("Estimated Waiting Time")
plt.grid(True)
plt.savefig("ppo_waiting_time.png", dpi=120)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(episode_ambulance_waiting)
plt.title("PPO Ambulance Waiting Time")
plt.xlabel("Episode")
plt.ylabel("Ambulance Wait")
plt.grid(True)
plt.savefig("ppo_ambulance_waiting_time.png", dpi=120)
plt.show()

pygame.quit()
