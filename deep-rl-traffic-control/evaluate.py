import os
import csv
import random
import pygame
import torch
import numpy as np
import matplotlib.pyplot as plt

from traffic_env import TrafficEnv
from dqn_agent import DQNAgent
from ppo_agent import PPOAgent

TEST_EPISODES = 10
MAX_STEPS = 40

DQN_MODEL_PATH = "dqn_traffic_model.pth"
PPO_MODEL_PATH = "ppo_model.pth"


# =========================
# SEED
# =========================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =========================
# ENV
# =========================
def create_env():
    env = TrafficEnv()
    env.frames_per_step = int(60 * 4)
    env.yellow_frames = int(60 * 1.5)
    env.min_green_steps = 2
    return env


# =========================
# TEST LOOP
# =========================
def run_test(env, name, action_fn, seed):

    print(f"\n===== {name} START (seed={seed}) =====", flush=True)

    episode_rewards = []
    logs = []

    for ep in range(TEST_EPISODES):

        print(f"\n--- Episode {ep+1} START ---", flush=True)

        state, _ = env.reset()
        total = 0

        for step in range(MAX_STEPS):

            action = action_fn(state)
            next_state, reward, done, trunc, _ = env.step(action)

            total += reward

            # 🔥 STEP DEBUG OUTPUT (İSTEDİĞİN KISIM)
            print(
                f"[{name}] ep={ep} step={step} "
                f"action={action} reward={reward:.3f} total={total:.3f}",
                flush=True
            )

            logs.append([name, seed, ep, step, action, reward, total])

            state = next_state

            if done or trunc:
                print(f"Episode {ep+1} early stop at step {step}", flush=True)
                break

        episode_rewards.append(total)

        print(f"✔ Episode {ep+1} TOTAL = {total:.3f}", flush=True)

    return {
        "algorithm": name,
        "seed": seed,
        "avg_reward": float(np.mean(episode_rewards)),
        "episode_rewards": episode_rewards,
        "logs": logs
    }

# =========================
# DQN
# =========================
def evaluate_dqn(env, seed):

    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n)
    agent.model.load_state_dict(torch.load(DQN_MODEL_PATH, map_location="cpu"))
    agent.model.eval()
    agent.epsilon = 0.0

    return run_test(env, "DQN", lambda s: agent.act(s), seed)


# =========================
# PPO (DETERMINISTIC - FIXED)
# =========================
def evaluate_ppo(env, seed):

    agent = PPOAgent(env.observation_space.shape[0], env.action_space.n)
    agent.policy.load_state_dict(torch.load(PPO_MODEL_PATH, map_location="cpu"))
    agent.policy.eval()

    def action_fn(state):
        state_t = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            logits, _ = agent.policy(state_t)

        dist = torch.distributions.Categorical(logits=logits)
        return dist.sample().item()

    return run_test(env, "PPO", action_fn, seed)


# =========================
# FIXED BASELINE
# =========================
def evaluate_fixed(env, seed):

    def action(_):
        evaluate_fixed.cnt += 1
        return (evaluate_fixed.cnt // 2) % 4

    evaluate_fixed.cnt = 0

    return run_test(env, "FIXED", action, seed)



# =========================
# SAVE RESULTS
# =========================
def save_results(results):

    os.makedirs("sonuclar", exist_ok=True)
    os.makedirs("sonuclar/loglar", exist_ok=True)
    os.makedirs("sunum/grafikler", exist_ok=True)

    # CSV
    with open("sonuclar/sonuclar.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["algo", "seed", "avg_reward"])

        for r in results:
            writer.writerow([r["algorithm"], r["seed"], r["avg_reward"]])

    # LOG
    with open("sonuclar/loglar/evaluate_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["algo","seed","ep","step","action","reward","total"])

        for r in results:
            writer.writerows(r["logs"])


# =========================
# PLOT EVAL CURVE
# =========================
def plot_eval_curve(result, name):

    rewards = result["episode_rewards"]

    plt.figure()
    plt.plot(rewards, marker="o", label="Episode Reward")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title(f"{name} Eval Curve")
    plt.grid()
    plt.legend()
    plt.savefig(f"sunum/grafikler/{name}_eval_curve.png")
    plt.show()


# =========================
# PLOT BASELINE
# =========================
def plot_baseline(results):

    names = [r["algorithm"] for r in results]
    values = [r["avg_reward"] for r in results]

    plt.figure()
    plt.bar(names, values)
    plt.xlabel("Algorithm")
    plt.ylabel("Average Reward")
    plt.title("Baseline Comparison")
    plt.grid(axis="y")
    plt.savefig("sunum/grafikler/baseline.png")
    plt.show()


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    seeds = [42, 7, 13, 99, 123]

    all_results = []

    for seed in seeds:

        set_seed(seed)
        env = create_env()
       
        all_results.append(evaluate_dqn(env, seed))
        all_results.append(evaluate_ppo(env, seed))
        all_results.append(evaluate_fixed(env, seed))

    save_results(all_results)

    # Eval curves (ilk seed üzerinden)
    plot_eval_curve(all_results[0], "DQN")
    plot_eval_curve(all_results[1], "PPO")

    plot_baseline(all_results)

    print("\n✔ DONE")

    pygame.quit()