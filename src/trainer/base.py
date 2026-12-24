"""Canonical rollout, optimization and monitoring for the models package.

The flat train.py is a process-compatible facade into this lifecycle. The active
main.py supplies explicit TwoLevel/CPU compatibility fields; classes do not fill
or mutate missing configuration fields behind the caller's back.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"

import csv
import pickle
import time

import torch
import torch.optim as optim
from setproctitle import setproctitle as ptitle

from environment import atari_env
import models as model


def _ensure_shared_grads(model, shared_model, gpu=False):
    """Copy or alias worker gradients onto the shared model.

    A level-one option head can be unused for a whole rollout, so its
    gradient stays absent until that option is played. CPU links a shared
    parameter the first time the worker produces its gradient, and clears
    the shared gradient when the worker gradient is absent. GPU copies the
    current worker gradient, or clears the shared gradient when it is absent.
    """
    for param, shared_param in zip(model.parameters(),
                                   shared_model.parameters()):
        if gpu:
            if param.grad is None:
                shared_param._grad = None
            else:
                shared_param._grad = param.grad.cpu()
        elif param.grad is None:
            shared_param._grad = None
        elif shared_param.grad is None:
            shared_param._grad = param.grad


class BaseTrainer:
    """Run the shared worker lifecycle while subclasses prepare batch losses.

    The six constructor arguments match the public process target. Setup
    occurs inside run, before its interrupt handler, preserving initialization
    order and exception boundaries. Subclasses select an Agent and implement
    _compute_batch_losses; _after_update defines memory lifecycle differences.
    Losses retain the existing seven-field tuple and summed logging weights.

    Args:
        rank: Worker index selecting its seed offset and configured device.
        args: Model, rollout, optimizer, monitoring and stopping configuration.
        shared_model: Parameters copied into the local model each rollout.
        optimizer: Shared-parameter optimizer, or None to construct one.
        env_conf: Environment-wrapper settings passed to atari_env.
        frames_total: Shared frame counter updated after each completed batch.

    The local Agent/model retains rollout graphs until backward. The common
    loop does not own their recurrence: named-output agents detach history in
    the default update hook, without modifying master-owned model state.
    """

    def __init__(self, rank, args, shared_model, optimizer, env_conf, frames_total):
        """Store worker inputs without constructing models or consuming RNG."""
        self.rank = rank
        self.args = args
        self.shared_model = shared_model
        self.optimizer = optimizer
        self.env_conf = env_conf
        self.frames_total = frames_total

    def _setup(self):
        """Seed, construct the environment/local model and initialize logs.

        Preserve environment creation before optimizer creation, then seed
        the environment and create its Agent/model. Model synchronization
        still happens at the start of each rollout, not during this setup.
        """
        ptitle(f"Train Agent: {self.rank}")
        self.gpu_id = self.args.gpu_ids[self.rank % len(self.args.gpu_ids)]
        torch.manual_seed(self.args.seed + self.rank)
        if self.gpu_id >= 0:
            torch.cuda.manual_seed(self.args.seed + self.rank)
        env = atari_env(self.args.env, self.env_conf, self.args)
        if self.optimizer is None:
            if self.args.optimizer == 'RMSprop':
                self.optimizer = optim.RMSprop(
                    self.shared_model.parameters(), lr=self.args.lr,
                )
            if self.args.optimizer == 'Adam':
                self.optimizer = optim.Adam(
                    self.shared_model.parameters(), lr=self.args.lr,
                    amsgrad=self.args.amsgrad,
                )
        env.seed(self.args.seed + self.rank)
        self.player = self.agent_class(None, env, self.args, None)
        self.player.gpu_id = self.gpu_id
        self.player.model = getattr(model, self.args.model_type)(
            self.player.env.observation_space.shape[0],
            self.player.env.action_space, self.args,
        )

        self.player.state = self.player.env.reset()
        if self.gpu_id >= 0:
            with torch.cuda.device(self.gpu_id):
                self.player.state = torch.from_numpy(self.player.state).float().cuda()
                self.player.model = self.player.model.cuda()
        else:
            self.player.state = torch.from_numpy(self.player.state).float()
        self.player.model.train()
        if len(self.args.distributed_step_size) > 0:
            self.num_steps = self.args.distributed_step_size[
                self.rank % len(self.args.distributed_step_size)
            ]
        else:
            self.num_steps = self.args.num_steps

        self.game_count = 0
        self.batch_count = 0
        self.loss_csv_path = None
        self.cosine_csv_path = None
        self.last_save = 0
        if self.args.monitor_losses:
            log_dir_path = f"{self.args.log_dir}{self.args.experiment_name}/"
            os.makedirs(log_dir_path, exist_ok=True)
            self.loss_csv_path = f"{log_dir_path}losses_rank{self.rank}.csv"
            with open(self.loss_csv_path, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([
                    'batch_num', 'policy_loss', 'value_loss', 'kld_loss',
                    'restoration_loss', 'value_intrinsic_loss',
                ])
        if self.args.monitor_cosine_const:
            log_dir_path = f"{self.args.log_dir}{self.args.experiment_name}/"
            os.makedirs(log_dir_path, exist_ok=True)
            self.cosine_csv_path = f"{log_dir_path}cosine_const_rank{self.rank}.csv"
            with open(self.cosine_csv_path, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(['batch_num', 'step_idx', 'cosine_const'])

    def _finish_episode(self):
        """Save optional features, then reset the environment observation.

        The Agent has already recorded terminal targets and performed its
        own memory lifecycle. Monitoring saves before clearing s_values.
        """
        self.game_count += 1
        if self.args.monitor_s and (
            self.game_count % self.args.monitor_s_save_interval == 0
            or self.game_count == 1
        ):
            # Save s values for this game
            s_data = {
                'game': self.game_count,
                'rank': self.rank,
                's_values': self.player.model.s_values
            }
            log_dir_path = f"{self.args.log_dir}{self.args.experiment_name}/"
            os.makedirs(log_dir_path, exist_ok=True)
            save_path = (
                f"{log_dir_path}s_monitor_{self.args.env}_rank{self.rank}"
                f"_game{self.game_count}.pkl"
            )
            print(f"Saving s monitoring data to: {save_path}")
            with open(save_path, 'wb') as f:
                pickle.dump(s_data, f)
            # Check if file was saved successfully
            if os.path.exists(save_path):
                print(f"S monitoring data saved successfully: {save_path}")
            else:
                print(f"ERROR: Failed to save s monitoring data to: {save_path}")
            # Clear s values for next games
        self.player.model.s_values = []

        self.player.eps_len = 0
        state = self.player.env.reset()
        if self.gpu_id >= 0:
            with torch.cuda.device(self.gpu_id):
                self.player.state = torch.from_numpy(state).float().cuda()
        else:
            self.player.state = torch.from_numpy(state).float()

    def _save_checkpoint(self):
        """Save rank-zero shared weights using the pre-increment frame count."""
        if (
            self.args.save_model_steps > 0
            and self.frames_total.value // self.args.save_model_steps
            > self.last_save
            and self.rank == 0
        ):
            self.last_save = (
                self.frames_total.value // self.args.save_model_steps
            )
            log_dir_path = f"{self.args.log_dir}{self.args.experiment_name}/"
            os.makedirs(log_dir_path, exist_ok=True)
            torch.save(
                self.shared_model.state_dict(),
                f"{log_dir_path}model_{self.frames_total.value}.dat",
            )

    def _log_losses(self, losses):
        """Write existing summed loss/cosine fields without changing weights.

        Batch numbering advances once when either monitor is enabled. The
        policy field and combined value meanings remain defined by each
        loss module; intrinsic logging does not apply its optimizer gate.
        """
        (_, policy_loss, value_loss, value_intrinsic_loss, restoration_loss,
         kld_loss, cosine_const_values) = losses
        # Save losses to CSV if monitoring is enabled
        if self.args.monitor_losses:
            self.batch_count += 1
            with open(self.loss_csv_path, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([
                    self.batch_count,
                    policy_loss.item(),
                    (0.5 * value_loss).item(),
                    kld_loss.item()
                    if isinstance(kld_loss, torch.Tensor) else kld_loss,
                    restoration_loss.item()
                    if isinstance(restoration_loss, torch.Tensor)
                    else restoration_loss,
                    (0.5 * value_intrinsic_loss).item()
                    if isinstance(value_intrinsic_loss, torch.Tensor)
                    else 0.5 * value_intrinsic_loss,
                ])
        elif self.args.monitor_cosine_const:
            self.batch_count += 1

        if self.args.monitor_cosine_const:
            with open(self.cosine_csv_path, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                for step_idx, cosine_const in enumerate(cosine_const_values):
                    writer.writerow([self.batch_count, step_idx, cosine_const])

    def _after_update(self):
        """Detach Agent-owned history after the optimizer step."""
        self.player.detach_memory()

    def run(self):
        """Collect and update rollouts, preserving the original operation order.

        The common loop synchronizes parameters, resets/detaches recurrent
        handles, samples actions, handles episode reset, computes losses,
        runs backward/shared-gradient transfer/optimizer, applies the memory
        hook, saves/logs, clears buffers and finally increments frames. Stop
        uses a strict greater-than comparison. Setup errors remain outside
        the KeyboardInterrupt/finally block, as in procedural trainers.
        """
        self._setup()
        player = self.player
        try:
            while True:
                if self.gpu_id >= 0:
                    with torch.cuda.device(self.gpu_id):
                        player.model.load_state_dict(
                            self.shared_model.state_dict(),
                        )
                else:
                    player.model.load_state_dict(self.shared_model.state_dict())
                if player.done:
                    if self.gpu_id >= 0:
                        with torch.cuda.device(self.gpu_id):
                            player.cx = torch.zeros(
                                1, self.args.hidden_size,
                            ).cuda()
                            player.hx = torch.zeros(
                                1, self.args.hidden_size,
                            ).cuda()
                    else:
                        player.cx = torch.zeros(1, self.args.hidden_size)
                        player.hx = torch.zeros(1, self.args.hidden_size)
                else:
                    player.cx = player.cx.data
                    player.hx = player.hx.data
                # 1. Play one rollout using current shared weights. Real Agent
                # forwards alone commit history; option probes never do.
                for step in range(self.num_steps):
                    player.action_train()
                    if player.done:
                        break
                if player.done:
                    self._finish_episode()
                # 2. Prepare terminal zeros or fixed-option bootstrap tails.
                # 3. The level-specific loss walks the rollout backward.
                losses = self._compute_batch_losses()
                total_loss = losses[0]
                # 4. Update shared parameters while preserving gradient aliases.
                # Shared CPU gradients keep pointing at worker tensors. Zero
                # those tensors in place: set-to-None defaults would break the
                # link on runtimes where Module.zero_grad changes its default.
                for param in player.model.parameters():
                    if param.grad is not None:
                        param.grad.detach_()
                        param.grad.zero_()
                touched = set()
                handles = []
                for param in player.model.parameters():
                    handles.append(param.register_hook(
                        lambda grad, key=id(param): touched.add(key) or grad
                    ))
                try:
                    total_loss.backward()
                finally:
                    for handle in handles:
                        handle.remove()
                for param in player.model.parameters():
                    if id(param) not in touched:
                        param.grad = None
                _ensure_shared_grads(
                    player.model, self.shared_model, gpu=self.gpu_id >= 0,
                )
                self.optimizer.step()
                # Histories persist, but their graphs stop at this boundary.
                # A true terminal reset already happened after target capture.
                self._after_update()
                # 5. Save/log before clearing buffers and advancing frame count.
                self._save_checkpoint()
                self._log_losses(losses)
                player.clear_actions()
                steps_taken = step + 1 if player.done else self.num_steps
                self.frames_total.value += steps_taken
                if self.frames_total.value > self.args.total_steps_stop:
                    break
        except KeyboardInterrupt:
            time.sleep(0.01)
            print("KeyboardInterrupt exception is caught")
        finally:
            print(f"train agent {self.rank} process finished")
