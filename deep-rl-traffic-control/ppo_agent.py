import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, state_size, action_size):
        super(ActorCritic, self).__init__()

        self.shared = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        self.actor = nn.Linear(64, action_size)
        self.critic = nn.Linear(64, 1)

    def forward(self, state):
        x = self.shared(state)

        action_logits = self.actor(x)
        state_value = self.critic(x)

        return action_logits, state_value


class PPOAgent:
    def __init__(self, state_size, action_size):
        self.gamma = 0.95
        self.eps_clip = 0.2
        self.k_epochs = 4
        self.learning_rate = 0.0003

        self.policy = ActorCritic(state_size, action_size)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.learning_rate)

        self.mse_loss = nn.MSELoss()

        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []

    def act(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            logits, _ = self.policy(state_tensor)
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        self.states.append(state_tensor)
        self.actions.append(action)
        self.log_probs.append(log_prob)

        return action.item()

    def remember(self, reward, done):
        self.rewards.append(reward)
        self.dones.append(done)

    def compute_returns(self):
        returns = []
        discounted_reward = 0

        for reward, done in zip(reversed(self.rewards), reversed(self.dones)):
            if done:
                discounted_reward = 0

            discounted_reward = reward + self.gamma * discounted_reward
            returns.insert(0, discounted_reward)

        returns = torch.FloatTensor(returns)

        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-7)

        return returns

    def update(self):
        if len(self.states) == 0:
            return

        old_states = torch.cat(self.states).detach()
        old_actions = torch.stack(self.actions).detach()
        old_log_probs = torch.stack(self.log_probs).detach()

        returns = self.compute_returns()

        for _ in range(self.k_epochs):
            logits, state_values = self.policy(old_states)
            dist = Categorical(logits=logits)

            new_log_probs = dist.log_prob(old_actions)
            entropy = dist.entropy()

            ratios = torch.exp(new_log_probs - old_log_probs)

            advantages = returns - state_values.squeeze().detach()

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            actor_loss = -torch.min(surr1, surr2)
            critic_loss = self.mse_loss(state_values.squeeze(), returns)

            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()

        self.clear_memory()

    def clear_memory(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()