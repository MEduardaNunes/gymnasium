import gymnasium as gym
import math
import random
import matplotlib
import matplotlib.pyplot as plt
from collections import namedtuple, deque
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import time
import os

# Set up do ambiente
os.environ["SDL_AUDIODRIVER"] = "dummy"

is_ipython = 'inline' in matplotlib.get_backend()
if is_ipython:
    from IPython import display


device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

# Rede Neural
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(state_size, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, action_size)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)


# Buffer de memória
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque([], maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    
    def __len__(self):
        return len(self.buffer)

# Agente
class CartPoleAgent:
    def __init__(self, env, learning_rate=3e-4, eps_start=0.9, eps_end=0.01, eps_decay=2500, tau=0.005, batch_size=128, gamma=0.99, memory_size=10000):
        state, _ = env.reset()
        self.env = env
        self.state_size = len(state)
        self.action_size = env.action_space.n
        self.steps_done = 0

        self.learning_rate = learning_rate
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.tau = tau
        self.batch_size = batch_size
        self.gamma = gamma
        self.memory_size = memory_size

        self.episode_durations = []
        self.losses = []
        self.eps_history = []
        self.wins = []
        self.wins_rates = []

        self.policy_net = DQN(self.state_size, self.action_size).to(device)
        self.target_net = DQN(self.state_size, self.action_size).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=self.learning_rate, amsgrad=True)
        self.memory = ReplayBuffer(self.memory_size)

    def get_action(self, state):
        sample = random.random()
        eps_threshold = self.eps_end + (self.eps_start - self.eps_end) * \
                math.exp(-1. * self.steps_done / self.eps_decay)

        self.eps_history.append(eps_threshold)
        self.steps_done += 1

        if sample > eps_threshold:
            with torch.no_grad():
                return self.policy_net(state).max(1).indices.view(1, 1) # Exploit
    
        else:
            return torch.tensor([[random.randrange(self.action_size)]], device=device, dtype=torch.long) # Explore

    def optimize_model(self):
        if len(self.memory) < self.batch_size:
            return

        transitions = self.memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))

        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), device=device, dtype=torch.bool)
        non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])

        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        state_action_values = self.policy_net(state_batch).gather(1, action_batch)

        next_state_values = torch.zeros(self.batch_size, device=device)
        with torch.no_grad():
            next_state_values[non_final_mask] = self.target_net(non_final_next_states).max(1).values

        expected_state_action_values = (next_state_values * self.gamma) + reward_batch

        criterion = nn.SmoothL1Loss()
        loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()

        self.losses.append(loss.item())

    def update_target_network(self):
        target_net_state_dict = self.target_net.state_dict()
        policy_net_state_dict = self.policy_net.state_dict()
        for key in target_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key] * self.tau + target_net_state_dict[key] * (1 - self.tau)
        self.target_net.load_state_dict(target_net_state_dict)

    def test(self, num_episodes=100):
        self.policy_net.eval()

        total_rewards = []

        for _ in range(num_episodes):
            state, _ = self.env.reset()
            state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            episode_over = False
            total_reward = 0

            while not episode_over:
                with torch.no_grad():
                    action = self.policy_net(state).argmax(dim=1).view(1,1)
                next_state, reward, terminated, truncated, _ = self.env.step(action.item())
                episode_over = terminated or truncated
                state = torch.tensor(next_state, dtype=torch.float32, device=device).unsqueeze(0)
                total_reward += reward

            total_rewards.append(total_reward)

        win_rate = np.mean(np.array(total_rewards) >= 500)
        std_reward = np.std(total_rewards)
        avg_reward = np.mean(total_rewards)

        print(f"Recompensa média: {avg_reward:.2f}")
        print(f"Desvio padrão: {std_reward:.2f}")
        print(f"Recompensa mínima: {np.min(total_rewards)}")
        print(f"Recompensa máxima: {np.max(total_rewards)}")
        print(f"Mediana: {np.median(total_rewards)}")
        print(f"Taxa de vitórias: {win_rate:.2f}")


def plot_durations(agent, show_result=False):
    plt.figure(1)
    durations_t = torch.tensor(agent.episode_durations, dtype=torch.float)
    if show_result:
        plt.title('Result')
    else:
        plt.clf()
        plt.title('Training...')
    plt.xlabel('Episode')
    plt.ylabel('Duration')
    plt.plot(durations_t.numpy())

    if len(durations_t) >= 100:
        means = durations_t.unfold(0, 100, 1).mean(1).view(-1)
        means = torch.cat((torch.zeros(99), means))
        plt.plot(means.numpy())

    plt.pause(0.001)

    if is_ipython:
        if not show_result:
            display.display(plt.gcf())
            display.clear_output(wait=True)
        else:
            display.display(plt.gcf())


def get_moving_avgs(arr, window, convolution_mode):
    return np.convolve(np.array(arr).flatten(), np.ones(window), mode=convolution_mode) / window


def plot(agent, rolling_length=500):
    fig, axs = plt.subplots(ncols=3, figsize=(15, 5))

    axs[0].set_title("Win rate")
    reward_moving_average = get_moving_avgs(agent.wins_rates, rolling_length, "valid")
    axs[0].plot(range(len(agent.wins_rates)), agent.wins_rates)
    axs[0].set_ylabel("Média de reward (~ taxa de vitória)")
    axs[0].set_xlabel("Episódio")

    axs[1].set_title("Episode lengths")
    length_moving_average = get_moving_avgs(agent.episode_durations, rolling_length, "valid")
    axs[1].plot(range(len(agent.episode_durations)), agent.episode_durations)
    axs[1].set_ylabel("Comprimento médio do episódio")
    axs[1].set_xlabel("Episódio")

    axs[2].set_title("Training Error")
    training_error_moving_average = get_moving_avgs(agent.losses, rolling_length, "same")
    axs[2].plot(range(len(training_error_moving_average)), training_error_moving_average)
    axs[2].set_ylabel("TD Error")
    axs[2].set_xlabel("Step")

    plt.tight_layout()
    plt.show()


def plot_epsilon_decay(agent):
    """Mostra como o epsilon (exploração) caiu ao longo dos episódios."""
    plt.figure(figsize=(8, 4))
    plt.plot(agent.eps_history)
    plt.title("Decaimento do epsilon (exploração vs exploração)")
    plt.xlabel("Step")
    plt.ylabel("Epsilon")
    plt.axhline(agent.eps_history[-1], color="red", linestyle="--", label="epsilon mínimo")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    # Setup do ambiente e agente
    env = gym.make("CartPole-v1")
    agent = CartPoleAgent(env)

    NUM_EPISODES = 500

    # Seed para reproducibilidade
    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    agent.env.reset(seed=seed)
    agent.env.action_space.seed(seed)
    agent.env.observation_space.seed(seed)
    if torch.cuda.is_available():
         torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    agent.policy_net.train()

    # Loop de treinamento
    print(f"Treinando com seed {seed}...")

    plt.ion()

    for episode in range(NUM_EPISODES):
        state, _ = env.reset(seed=seed + episode)
        state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        done = False
        total_reward = 0

        while not done:
            action = agent.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action.item())
            reward_value = reward
            reward = torch.tensor([reward], device=device)
            done = terminated or truncated

            if terminated:
                next_state = None
            else:
                next_state = torch.tensor(next_state, dtype=torch.float32, device=device).unsqueeze(0)

            agent.memory.push(state, action, next_state, reward)
            state = next_state
            total_reward += reward_value

            agent.optimize_model()    
            agent.update_target_network()

            if done:
                agent.episode_durations.append(total_reward)
                plot_durations(agent, show_result=False)
                break

        agent.wins.append(1 if total_reward >= 500 else 0)       
    
    plot_durations(agent, show_result=True)
    plt.ioff()
    plt.show()

    window = 50
    for i in range(len(agent.wins) - NUM_EPISODES, len(agent.wins)):
        start = max(len(agent.wins) - NUM_EPISODES, i - window + 1)
        agent.wins_rates.append(np.mean(agent.wins[start:i + 1]))

    agent.test()

    plot(agent)
    plot_epsilon_decay(agent)

    agent.env.close()

if __name__ == "__main__":
    main()