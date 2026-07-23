import random
from collections import deque
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib import pyplot as plt
import time
import os

os.environ["SDL_AUDIODRIVER"] = "dummy"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GAMMA = 0.99
LR = 1e-4
BATCH_SIZE = 64
MEMORY_SIZE = 100000

EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.997

TARGET_UPDATE = 250
NUM_EPISODES = 1000
TRAIN_START = 1000
TRAIN_INTERVAL = 1

GRAD_CLIP_NORM = 10.0


# Rede Neural
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )

    def forward(self, x):
        return self.network(x)


# Replay Buffer
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append(
            (state, action, reward, next_state, done)
        )

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# Escolha da ação (e-greedy)
def get_action(state, epsilon, policy_net, action_space):
    if np.random.rand() < epsilon:
        return action_space.sample()  # explore

    state_t = torch.from_numpy(np.array(state, dtype=np.float32)).unsqueeze(0).to(DEVICE)

    policy_net.eval()
    with torch.no_grad():
        q_values = policy_net(state_t)

    return torch.argmax(q_values, dim=1).item()  # exploit


# Treinamento
def optimize_model(policy_net, target_net, optimizer, criterion, memory):
    if len(memory) < BATCH_SIZE:
        return None

    states, actions, rewards, next_states, dones = memory.sample(BATCH_SIZE)

    states = torch.from_numpy(states).to(DEVICE)
    actions = torch.from_numpy(actions).unsqueeze(1).to(DEVICE)
    rewards = torch.from_numpy(rewards).unsqueeze(1).to(DEVICE)
    next_states = torch.from_numpy(next_states).to(DEVICE)
    dones = torch.from_numpy(dones).unsqueeze(1).to(DEVICE)

    policy_net.train()
    current_q = policy_net(states).gather(1, actions)

    with torch.no_grad():
        next_actions = policy_net(next_states).argmax(dim=1, keepdim=True)
        next_q = target_net(next_states).gather(1, next_actions)
        target_q = rewards + GAMMA * next_q * (1 - dones)

    loss = criterion(current_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), GRAD_CLIP_NORM)
    optimizer.step()

    return loss.item()


def test_agent(env, policy_net, num_episodes=100):
    total_rewards = []

    for _ in range(num_episodes):
        state, _ = env.reset()
        episode_over = False
        total_reward = 0

        while not episode_over:
            action = get_action(state, epsilon=0.0, policy_net=policy_net, action_space=env.action_space)
            next_state, reward, terminated, truncated, _ = env.step(action)
            episode_over = terminated or truncated
            state = next_state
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


def visualize_agent(policy_net):
    env = gym.make("CartPole-v1", render_mode="human")

    state, _ = env.reset()
    done = False

    policy_net.eval()

    while not done:
        action = get_action(
            state,
            epsilon=0.0,
            policy_net=policy_net,
            action_space=env.action_space
        )

        state, _, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        time.sleep(0.02)


def moving_average(data, window=50):
    return np.convolve(data, np.ones(window)/window, mode='valid')


def plot_metrics(episode_rewards, episode_lengths, epsilons, losses, loss_window=100):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    rewards_ma = moving_average(episode_rewards)
    axes[0, 0].plot(episode_rewards, alpha=0.3, label="Original")
    axes[0, 0].plot(rewards_ma, label="Média Móvel")
    axes[0, 0].set_title("Recompensa por Episódio")
    axes[0, 0].set_xlabel("Episódio")
    axes[0, 0].set_ylabel("Recompensa")
    axes[0, 0].legend()

    lengths_ma = moving_average(episode_lengths)
    axes[0, 1].plot(episode_lengths, alpha=0.3, label="Original")
    axes[0, 1].plot(lengths_ma, label="Média Móvel")
    axes[0, 1].set_title("Duração do Episódio")
    axes[0, 1].set_xlabel("Episódio")
    axes[0, 1].set_ylabel("Duração")
    axes[0, 1].legend()

    axes[1, 0].plot(epsilons)
    axes[1, 0].set_title("Epsilon por Episódio")
    axes[1, 0].set_xlabel("Episódio")
    axes[1, 0].set_ylabel("Epsilon")

    losses_ma = moving_average(losses, window=loss_window)
    axes[1, 1].plot(losses, alpha=0.3, label="Original")
    axes[1, 1].plot(losses_ma, label="Média Móvel")
    axes[1, 1].set_title("Erro de Treinamento (média móvel)")
    axes[1, 1].set_xlabel("Passo de Treinamento")
    axes[1, 1].set_ylabel("Erro")
    axes[1, 1].legend()

    fig.tight_layout()
    plt.show()


def plot_win_rate(win_rates):
    plt.figure(figsize=(8, 6))
    plt.plot(win_rates)
    plt.title("Taxa de Vitórias (Média Móvel)")
    plt.xlabel("Episódio")
    plt.ylabel("Taxa de Vitórias")
    plt.ylim(0, 1)
    plt.grid()
    plt.tight_layout()
    plt.show()


def main():
    env = gym.make("CartPole-v1")

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    episode_rewards = []
    episode_lengths = []
    epsilons = []
    losses = []
    wins = []
    win_rates = []


    for seed in [0, 1, 2]:
        global_step = 0

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        env.reset(seed=seed)
        env.action_space.seed(seed)

        policy_net = DQN(state_size, action_size).to(DEVICE)
        target_net = DQN(state_size, action_size).to(DEVICE)
        target_net.load_state_dict(policy_net.state_dict())
        target_net.eval()

        optimizer = optim.Adam(policy_net.parameters(), lr=LR, eps=1e-5)
        criterion = nn.SmoothL1Loss()

        memory = ReplayBuffer(MEMORY_SIZE)
        epsilon = EPSILON_START

        print(f"Treinando com seed {seed}...")

        for _ in range(NUM_EPISODES):
            state, _ = env.reset()
            episode_over = False
            total_reward = 0

            while not episode_over:
                action = get_action(state, epsilon, policy_net, env.action_space)
                next_state, reward, terminated, truncated, _ = env.step(action)
                episode_over = terminated or truncated

                memory.push(state, action, reward, next_state, episode_over)

                loss = None
                if len(memory) >= TRAIN_START and global_step % TRAIN_INTERVAL == 0:
                    loss = optimize_model(policy_net, target_net, optimizer, criterion, memory)
                    if loss is not None:
                        losses.append(loss)

                state = next_state
                total_reward += reward

                global_step += 1
                
                if global_step % TARGET_UPDATE == 0:
                    target_net.load_state_dict(policy_net.state_dict())

            epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
            episode_rewards.append(total_reward)
            episode_lengths.append(total_reward)  # em CartPole recompensa = duração
            epsilons.append(epsilon)
            wins.append(1 if total_reward >= 500 else 0)  # vitória = atingiu o limite de passos

            print(f"Episódio {len(episode_rewards)}: Recompensa = {total_reward}, Epsilon = {epsilon:.4f}")
            

        window = 50
        for i in range(len(wins) - NUM_EPISODES, len(wins)):
            start = max(len(wins) - NUM_EPISODES, i - window + 1)
            win_rates.append(np.mean(wins[start:i + 1]))

        test_agent(env, policy_net)
        visualize_agent(policy_net)

    plot_metrics(episode_rewards, episode_lengths, epsilons, losses)
    plot_win_rate(win_rates)

    env.close()


if __name__ == "__main__":
    main()