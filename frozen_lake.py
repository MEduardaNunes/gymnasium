# COMANDO PARA RODAR: python frozen_lake.py
import gymnasium as gym
import numpy as np
from collections import defaultdict
from matplotlib import pyplot as plt
from gymnasium.wrappers import RecordEpisodeStatistics


class FrozenLakeAgent:
    def __init__(self, env, learning_rate=0.1, initial_epsilon=1.0, epsilon_decay=0.99, final_epsilon=0.1, discount_factor=0.99):
        self.env = env
        self.q_table = defaultdict(lambda: np.zeros(env.action_space.n))
        self.learning_rate = learning_rate
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon
        self.discount_factor = discount_factor
        self.training_error = []
        self.epsilon_history = []

    def get_action(self, obs):
        if np.random.rand() < self.epsilon:
            return self.env.action_space.sample()  # explore

        return np.argmax(self.q_table[obs])  # exploit

    def get_action_random(self, env):
        return env.action_space.sample()

    def update_q_table(self, state, action, reward, terminated, next_state):
        best_next_action = (not terminated) * np.max(self.q_table[next_state])
        td_target = reward + self.discount_factor * best_next_action
        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.learning_rate * td_error
        self.training_error.append(td_error)

    def decay_epsilon(self):
        self.epsilon_history.append(self.epsilon)  # NOVO
        self.epsilon = max(self.final_epsilon, self.epsilon * self.epsilon_decay)


def get_moving_avgs(arr, window, convolution_mode):
    return np.convolve(np.array(arr).flatten(), np.ones(window), mode=convolution_mode) / window


def plot(episode_rewards, episode_lengths, agent, rolling_length=500):
    """Gráficos gerais de treinamento: reward, tamanho do episódio e erro TD.
    Recebe listas próprias (episode_rewards/episode_lengths) em vez do
    return_queue/length_queue do wrapper, que por padrão só guarda os
    últimos 100 episódios e por isso "esquece" o treino inteiro."""
    fig, axs = plt.subplots(ncols=3, figsize=(15, 5))

    axs[0].set_title("Episode rewards (win rate)")
    reward_moving_average = get_moving_avgs(episode_rewards, rolling_length, "valid")
    axs[0].plot(range(len(reward_moving_average)), reward_moving_average)
    axs[0].set_ylabel("Média de reward (~ taxa de vitória)")
    axs[0].set_xlabel("Episódio")

    axs[1].set_title("Episode lengths")
    length_moving_average = get_moving_avgs(episode_lengths, rolling_length, "valid")
    axs[1].plot(range(len(length_moving_average)), length_moving_average)
    axs[1].set_ylabel("Comprimento médio do episódio")
    axs[1].set_xlabel("Episódio")

    axs[2].set_title("Training Error")
    training_error_moving_average = get_moving_avgs(agent.training_error, rolling_length, "same")
    axs[2].plot(range(len(training_error_moving_average)), training_error_moving_average)
    axs[2].set_ylabel("TD Error")
    axs[2].set_xlabel("Step")

    plt.tight_layout()
    plt.show()


def plot_epsilon_decay(agent):
    """Mostra como o epsilon (exploração) caiu ao longo dos episódios."""
    plt.figure(figsize=(8, 4))
    plt.plot(agent.epsilon_history)
    plt.title("Decaimento do epsilon (exploração vs exploração)")
    plt.xlabel("Episódio")
    plt.ylabel("Epsilon")
    plt.axhline(agent.final_epsilon, color="red", linestyle="--", label="epsilon mínimo")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_success_rate_blocks(episode_rewards, block_size=1000):
    """Taxa de sucesso (episódios com reward > 0) por bloco de episódios.
    Mais claro que a média móvel contínua para ver a evolução em etapas."""
    rewards = np.array(episode_rewards).flatten()
    n_blocks = len(rewards) // block_size
    success_rates = [
        np.mean(rewards[i * block_size:(i + 1) * block_size] > 0)
        for i in range(n_blocks)
    ]

    plt.figure(figsize=(8, 4))
    plt.bar(range(n_blocks), success_rates, width=0.9)
    plt.title(f"Taxa de sucesso por blocos de {block_size} episódios")
    plt.xlabel(f"Bloco (cada bloco = {block_size} episódios)")
    plt.ylabel("Taxa de sucesso")
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.show()


def plot_q_table_policy(agent, map_size=4):
    """Heatmap do valor de estado (max Q) + setas indicando a melhor ação em cada célula.
    Ações do FrozenLake: 0=esquerda, 1=baixo, 2=direita, 3=cima."""
    arrows = {0: "←", 1: "↓", 2: "→", 3: "↑"}

    value_grid = np.zeros((map_size, map_size))
    policy_grid = np.empty((map_size, map_size), dtype=object)

    for state in range(map_size * map_size):
        row, col = divmod(state, map_size)
        q_values = agent.q_table[state]
        value_grid[row, col] = np.max(q_values)
        policy_grid[row, col] = arrows[np.argmax(q_values)] if np.any(q_values != 0) else ""

    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(value_grid, cmap="viridis")

    for row in range(map_size):
        for col in range(map_size):
            ax.text(col, row, policy_grid[row, col], ha="center", va="center",
                    color="white", fontsize=16, fontweight="bold")

    ax.set_title("Função de valor (cor) e política aprendida (setas)")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, label="max Q(s,a)")
    plt.tight_layout()
    plt.show()


def test_agent(agent, env, num_episodes=100):
    total_rewards = []
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0

    for _ in range(num_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0

        while not done:
            action = agent.get_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            obs = next_obs

        total_rewards.append(total_reward)

    win_rate = np.mean(np.array(total_rewards) > 0)
    avg_reward = np.mean(total_rewards)

    print(f"Average reward over {num_episodes} episodes: {avg_reward}")
    print(f"Win rate over {num_episodes} episodes: {win_rate}")
    agent.epsilon = old_epsilon


# Criando o ambiente de treinamento
env = gym.make("FrozenLake-v1", is_slippery=False)
env = RecordEpisodeStatistics(env)

# Criando agente
agent = FrozenLakeAgent(env, learning_rate=0.1, initial_epsilon=1.0, epsilon_decay=0.9995, final_epsilon=0.1, discount_factor=0.99)

episode_rewards = []
episode_lengths = []

# Treinando o agente com Q-Learning
for _ in range(50000):
    observation, info = env.reset()
    episode_over = False
    total_reward = 0
    steps = 0

    while not episode_over:
        action = agent.get_action(observation)

        next_observation, reward, terminated, truncated, info = env.step(action)
        agent.update_q_table(observation, action, reward, terminated, next_observation)

        total_reward += reward
        steps += 1
        episode_over = terminated or truncated
        observation = next_observation

    episode_rewards.append(total_reward)
    episode_lengths.append(steps)
    agent.decay_epsilon()

# Plotando resultados do treinamento (janela maior, mais legível em 50k episódios)
plot(episode_rewards, episode_lengths, agent, rolling_length=500)
plot_epsilon_decay(agent)
plot_success_rate_blocks(episode_rewards, block_size=1000)
plot_q_table_policy(agent, map_size=4)

# Testando agente
test_agent(agent, env)

env.close()