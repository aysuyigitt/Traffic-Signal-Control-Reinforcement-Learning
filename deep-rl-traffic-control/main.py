from traffic_env import TrafficEnv
from dqn_agent import DQNAgent
import traffic_env_base as sim

import pygame
import sys
import time

# Environment ve ajan oluştur
env = TrafficEnv()

state_size = env.observation_space.shape[0]
action_size = env.action_space.n

agent = DQNAgent(state_size, action_size)

clock = pygame.time.Clock()

# DQN'in kaç saniyede bir karar vereceği
decision_interval = 5
last_decision_time = time.time()

# Episode ayarları
episodes = 10
max_steps = 50
batch_size = 32

episode = 1
step = 0
total_reward = 0

state, _ = env.reset()
current_action = sim.currentGreen

sim.init_display()

print(f"\nEpisode {episode} başladı")

while True:

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

    now = time.time()

    # DQN belli aralıklarla karar versin
    if now - last_decision_time >= decision_interval:

        action = agent.act(state)

        if action != sim.currentGreen:
            sim.currentYellow = 1

            # Sarı faz
            for _ in range(30):
                sim.update_simulation_step()
                sim.render_simulation(
                    action=action,
                    reward=env.last_reward,
                    state=env.get_state()
                )
                clock.tick(60)

            sim.currentYellow = 0
            sim.currentGreen = action

        next_state = env.get_state()
        reward = env.calculate_reward()
        env.last_reward = reward

        done = False

        agent.remember(
            state,
            action,
            reward,
            next_state,
            done
        )

        if len(agent.memory) >= batch_size:
            agent.replay(batch_size)

        total_reward += reward

        print(
            f"Episode: {episode} | "
            f"Step: {step} | "
            f"State: {next_state} | "
            f"Action: {action} | "
            f"Reward: {reward} | "
            f"Total Reward: {total_reward} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )

        state = next_state
        current_action = action
        step += 1
        last_decision_time = now

        # Episode bitişi
        if step >= max_steps:
            print(f"Episode {episode} Reward: {total_reward}")

            episode += 1

            if episode > episodes:
                print("\nTraining completed.")
                pygame.quit()
                sys.exit()

            state, _ = env.reset()
            current_action = sim.currentGreen
            step = 0
            total_reward = 0

            print(f"\nEpisode {episode} başladı")

    # Araçlar sürekli aksın
    sim.update_simulation_step()

    sim.render_simulation(
        action=current_action,
        reward=env.last_reward,
        state=env.get_state()
    )

    clock.tick(60)