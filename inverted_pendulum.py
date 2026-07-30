import warnings
warnings.filterwarnings("ignore")
from torch import multiprocessing


from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import torch
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn
from torchrl.collectors import SyncDataCollector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs import (Compose, DoubleToFloat, ObservationNorm, StepCounter,
                          TransformedEnv)
from torchrl.envs.libs.gym import GymEnv
from torchrl.envs.utils import check_env_specs, ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from tqdm import tqdm


is_fork = multiprocessing.get_start_method() == "fork"
device = (
    torch.device(0)
    if torch.cuda.is_available() and not is_fork
    else torch.device("cpu")
)

def get_moving_avgs(arr, window, convolution_mode):
    return np.convolve(np.array(arr).flatten(), np.ones(window), mode=convolution_mode) / window

class InvertedPendulum():
    def __init__(self):
        self.num_cells = 256
        self.learning_rate = 3e-4
        self.max_grad_norm = 1.0
        self.frames_per_batch = 1_000
        self.total_frames = 1_000_000
        self.sub_batch_size = 64
        self.num_epochs_opt = 10
        self.clip_epsilon = (0.2)
        self.gamma = 0.99
        self.lmbda = 0.95
        self.entropy_eps = 1e-4

        base_env = GymEnv("InvertedDoublePendulum-v4", device=device)
        self.env = TransformedEnv(
        base_env,
        Compose(
            # normalize observations
            ObservationNorm(in_keys=["observation"]),
            DoubleToFloat(),
            StepCounter(),
            ),
        )
        self.env.transform[0].init_stats(num_iter=1000, reduce_dim=0, cat_dim=0)

        self.actor_net = nn.Sequential(
            nn.LazyLinear(self.num_cells, device=device),
            nn.Tanh(),
            nn.LazyLinear(self.num_cells, device=device),
            nn.Tanh(),
            nn.LazyLinear(self.num_cells, device=device),
            nn.Tanh(),
            nn.LazyLinear(2 * self.env.action_spec.shape[-1], device=device),
            NormalParamExtractor(),
        )

        self.policy_module = TensorDictModule(
            self.actor_net, in_keys=["observation"], out_keys=["loc", "scale"]
        )

        self.policy_module = ProbabilisticActor(
            module=self.policy_module,
            spec=self.env.action_spec,
            in_keys=["loc", "scale"],
            distribution_class=TanhNormal,
            distribution_kwargs={
                "low": self.env.action_spec.space.low,
                "high": self.env.action_spec.space.high,
            },
            return_log_prob=True,
        )

        self.value_net = nn.Sequential(
            nn.LazyLinear(self.num_cells, device=device),
            nn.Tanh(),
            nn.LazyLinear(self.num_cells, device=device),
            nn.Tanh(),
            nn.LazyLinear(self.num_cells, device=device),
            nn.Tanh(),
            nn.LazyLinear(1, device=device),
        )

        self.value_module = ValueOperator(
            module=self.value_net,
            in_keys=["observation"],
        )

        with torch.no_grad():
            td = self.env.reset()
            self.policy_module(td)
            self.value_module(td)

        self.collector = SyncDataCollector(
            self.env,
            self.policy_module,
            frames_per_batch=self.frames_per_batch,
            total_frames=self.total_frames,
            split_trajs=False,
            device=device,
        )

        self.replay_buffer = ReplayBuffer(
            storage=LazyTensorStorage(max_size=self.frames_per_batch),
            sampler=SamplerWithoutReplacement(),
        )

        self.advantage_module = GAE(
            gamma=self.gamma, lmbda=self.lmbda, value_network=self.value_module, average_gae=True, device=device,
        )

        self.loss_module = ClipPPOLoss(
            actor_network=self.policy_module,
            critic_network=self.value_module,
            clip_epsilon=self.clip_epsilon,
            entropy_bonus=bool(self.entropy_eps),
            entropy_coef=self.entropy_eps,
            # these keys match by default but we set this for completeness
            critic_coef=1.0,
            loss_critic_type="smooth_l1",
        )

        self.optim = torch.optim.Adam(self.loss_module.parameters(), self.learning_rate)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optim, self.total_frames // self.frames_per_batch, 0.0
        )

        self.logs = defaultdict(list)

    def optimize_loop(self):
        for _ in range(self.frames_per_batch // self.sub_batch_size):
            sub_data = self.replay_buffer.sample(self.sub_batch_size)
            loss_vals = self.loss_module(sub_data.to(device))
            loss_value = (
                loss_vals["loss_objective"] +
                loss_vals["loss_critic"] +
                loss_vals["loss_entropy"]
            )

            self.logs["losses"].append(loss_value.item())

            loss_value.backward()
            torch.nn.utils.clip_grad_norm(self.loss_module.parameters(), self.max_grad_norm)
            self.optim.step()
            self.optim.zero_grad()

    def evaluate_policy(self):
        with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
            eval_rollout = self.env.rollout(1000, self.policy_module)

            self.logs["eval reward"].append(eval_rollout["next", "reward"].mean().item())
            self.logs["eval reward (sum)"].append(
                eval_rollout["next", "reward"].sum().item()
            )
            self.logs["eval step_count"].append(
                eval_rollout["step_count"].max().item()
            )

            del eval_rollout

            return (
                f"eval cumulative reward: {self.logs['eval reward (sum)'][-1]: 4.4f} "
                f"(init: {self.logs['eval reward (sum)'][0]: 4.4f}), "
                f"eval step-count: {self.logs['eval step_count'][-1]}"
            )

    def save_info(self, tensordict_data, progress_bar):
        self.logs["reward"].append(tensordict_data["next", "reward"].mean().item())
        progress_bar.update(tensordict_data.numel())
        self.logs["step_count"].append(tensordict_data["step_count"].max().item())
        self.logs["lr"].append(self.optim.param_groups[0]["lr"])

        cum_reward_str = (
            f"average reward = {self.logs['reward'][-1]: 4.4f} (init = {self.logs['reward'][0]: 4.4f})" 
        )
        stepcount_str = f"step count (max): {self.logs['step_count'][-1]}"
        lr_str = f"lr policy: {self.logs['lr'][-1]: 4.4f}"

        return cum_reward_str, stepcount_str, lr_str

    def plot_logs(self):
        plt.figure(figsize=(10, 10))

        plt.subplot(3, 2, 1)
        plt.plot(self.logs["reward"])
        plt.title("Training rewards (average)")

        plt.subplot(3, 2, 2)
        plt.plot(self.logs["step_count"])
        plt.title("Max step count (training)")

        plt.subplot(3, 2, 3)
        plt.plot(self.logs["eval reward (sum)"])
        plt.title("Return (test)")

        plt.subplot(3, 2, 4)
        plt.plot(self.logs["eval step_count"])
        plt.title("Max step count (test)")

        plt.subplot(3, 2, 5)
        plt.plot(get_moving_avgs(self.logs["losses"], 500, "same"))
        plt.title("Training error")

        plt.subplot(3, 2, 6)
        plt.plot(self.logs["lr"])
        plt.title("Learning rate")

        plt.show() 


def main():
    agent = InvertedPendulum()

    progress_bar = tqdm(total = agent.total_frames)
    eval_str = ""

    for i, tensordict_data in enumerate(agent.collector):
        for _ in range(agent.num_epochs_opt):
            agent.advantage_module(tensordict_data)
            data_view = tensordict_data.reshape(-1)
            agent.replay_buffer.extend(data_view.cpu())

            agent.optimize_loop()

        cum_reward_str, stepcount_str, lr_str = agent.save_info(tensordict_data, progress_bar)

        if i % 10 == 0:
            eval_str = agent.evaluate_policy()

        progress_bar.set_description(", ".join([eval_str, cum_reward_str, stepcount_str, lr_str]))

        agent.scheduler.step()

    agent.plot_logs()


if __name__ == "__main__":
    main()