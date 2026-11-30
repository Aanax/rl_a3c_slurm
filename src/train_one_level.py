from __future__ import division
import os
os.environ["OMP_NUM_THREADS"] = "1"
from setproctitle import setproctitle as ptitle
import torch
import torch.optim as optim

from environment import atari_env
from utils import ensure_shared_grads
import model
from oracle_loss import compute_oracle_losses
from player_util import Agent
import time
import pickle
import csv


def train(rank, args, shared_model, optimizer, env_conf, frames_total):
    ptitle(f"Train Agent: {rank}")
    gpu_id = args.gpu_ids[rank % len(args.gpu_ids)]
    torch.manual_seed(args.seed + rank)
    if gpu_id >= 0:
        torch.cuda.manual_seed(args.seed + rank)
    hidden_size = args.hidden_size
    env = atari_env(args.env, env_conf, args)
    if optimizer is None:
        if args.optimizer == 'RMSprop':
            optimizer = optim.RMSprop(shared_model.parameters(), lr=args.lr)
        if args.optimizer == 'Adam':
            optimizer = optim.Adam(
                shared_model.parameters(), lr=args.lr, amsgrad=args.amsgrad)
    env.seed(args.seed + rank)
    player = Agent(None, env, args, None)
    player.gpu_id = gpu_id
    player.model = getattr(model, args.model_type)(player.env.observation_space.shape[0], player.env.action_space, args)

    player.state = player.env.reset()
    if gpu_id >= 0:
        with torch.cuda.device(gpu_id):
            player.state = torch.from_numpy(player.state).float().cuda()
            player.model = player.model.cuda()
    else:
        player.state = torch.from_numpy(player.state).float()
    player.model.train()
    if len(args.distributed_step_size) > 0:
        num_steps = args.distributed_step_size[rank%len(args.distributed_step_size)]
    else:
        num_steps = args.num_steps

    game_count = 0
    batch_count = 0
    loss_csv_path = None
    cosine_csv_path = None
    last_save = 0
    if args.monitor_losses:
        log_dir_path = f"{args.log_dir}{args.experiment_name}/"
        os.makedirs(log_dir_path, exist_ok=True)
        loss_csv_path = f"{log_dir_path}losses_rank{rank}.csv"
        with open(loss_csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['batch_num', 'policy_loss', 'value_loss', 'kld_loss', 'restoration_loss', 'value_intrinsic_loss'])
    if args.monitor_cosine_const:
        log_dir_path = f"{args.log_dir}{args.experiment_name}/"
        os.makedirs(log_dir_path, exist_ok=True)
        cosine_csv_path = f"{log_dir_path}cosine_const_rank{rank}.csv"
        with open(cosine_csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['batch_num', 'step_idx', 'cosine_const'])
    try:
        while 1:
            if gpu_id >= 0:
                with torch.cuda.device(gpu_id):
                    player.model.load_state_dict(shared_model.state_dict())
            else:
                player.model.load_state_dict(shared_model.state_dict())
            if player.done:
                if gpu_id >= 0:
                    with torch.cuda.device(gpu_id):
                        player.cx = torch.zeros(1, hidden_size).cuda()
                        player.hx = torch.zeros(1, hidden_size).cuda()
                else:
                    player.cx = torch.zeros(1, hidden_size)
                    player.hx = torch.zeros(1, hidden_size)
            else:
                player.cx = player.cx.data
                player.hx = player.hx.data
            for step in range(num_steps):
                player.action_train()

                if player.done:
                    break

            if player.done:
                game_count += 1
                if args.monitor_s and (game_count % args.monitor_s_save_interval == 0 or game_count == 1):
                    # Save s values for this game
                    s_data = {
                        'game': game_count,
                        'rank': rank,
                        's_values': player.model.s_values
                    }
                    log_dir_path = f"{args.log_dir}{args.experiment_name}/"
                    os.makedirs(log_dir_path, exist_ok=True)
                    save_path = f"{log_dir_path}s_monitor_{args.env}_rank{rank}_game{game_count}.pkl"
                    print(f"Saving s monitoring data to: {save_path}")
                    with open(save_path, 'wb') as f:
                        pickle.dump(s_data, f)
                    # Check if file was saved successfully
                    if os.path.exists(save_path):
                        print(f"S monitoring data saved successfully: {save_path}")
                    else:
                        print(f"ERROR: Failed to save s monitoring data to: {save_path}")
                    # Clear s values for next games
                player.model.s_values = []

                player.eps_len = 0
                state = player.env.reset()
                if gpu_id >= 0:
                    with torch.cuda.device(gpu_id):
                        player.state = torch.from_numpy(state).float().cuda()
                else:
                    player.state = torch.from_numpy(state).float()

            if gpu_id >= 0:
                with torch.cuda.device(gpu_id):
                    R = torch.zeros(1, 1).cuda()
                    R_intrinsic = torch.zeros(1, 1).cuda()
            else:
                R = torch.zeros(1, 1)
                R_intrinsic = torch.zeros(1, 1)
            model_output = None
            # Terminal rollouts have no bootstrap output to identify the intrinsic critic.
            w_intrinsic = float(isinstance(player.model, (
                model.A3CRules2378OracleIntrinsicCritic,
                model.A3CRules2378OracleFCIntrinsicCritic,
                model._IntrinsicCriticMixin,
            )))
            if not player.done:
                bootstrap_shared_state = None
                if isinstance(player.model, model._SharedFeatureDiffMixin):
                    bootstrap_shared_state = (
                        player.model.prev_shared,
                        player.model.memdiff_sum,
                        player.model.memdiff_count,
                        player.model.memdiff_w,
                        player.model.memdiff_w_prev,
                    )
                try:
                    state = player.state
                    model_output = player.model(
                        state.unsqueeze(0), player.hx, player.cx
                    )
                    if isinstance(player.model, model._FutureSharedDiffTargetMixin):
                        player.shared_states.append(model_output[-1].detach())
                    value = model_output[0]
                    R = value.detach()
                    if isinstance(player.model, (model.A3CRules2378OracleIntrinsicCritic, model.A3CRules2378OracleFCIntrinsicCritic, model._IntrinsicCriticMixin)) and len(model_output) >= 6:
                        R_intrinsic = model_output[5].detach()
                        w_intrinsic = 1.0
                    else:
                        R_intrinsic = value.detach()
                        w_intrinsic = 0.0
                finally:
                    if bootstrap_shared_state is not None:
                        (player.model.prev_shared,
                         player.model.memdiff_sum,
                         player.model.memdiff_count,
                         player.model.memdiff_w,
                         player.model.memdiff_w_prev) = bootstrap_shared_state
            player.values.append(R)
            player.values_intrinsic.append(R_intrinsic)
            (
                policy_loss,
                value_loss,
                value_intrinsic_loss,
                restoration_loss,
                cosine_const_values,
            ) = compute_oracle_losses(args, player, R, R_intrinsic, w_intrinsic)

            # Additional losses for VAE models (only compute if weights > 0)
            kld_loss = 0
            if args.w_kld_loss > 0:
                for i in range(len(player.rewards)):
                    if args.w_kld_loss > 0 and len(player.kls) > i:
                        kld_loss += args.w_kld_loss * player.kls[i]

            total_loss = policy_loss + 0.5 * value_loss + kld_loss + restoration_loss + 0.5 * value_intrinsic_loss * w_intrinsic
            player.model.zero_grad()
            total_loss.backward()
            ensure_shared_grads(player.model, shared_model, gpu=gpu_id >= 0)
            optimizer.step()

            # Detach prev_shared at the batch boundary: the model keeps the graph in
            # prev_shared for within-rollout BPTT (see _SharedFeatureDiffMixin); detaching it
            # here stops the next batch's first diff from backpropagating into this freed graph.
            if getattr(player.model, 'prev_shared', None) is not None:
                player.model.prev_shared = player.model.prev_shared.detach()
            if getattr(player.model, 'memdiff_sum', None) is not None:
                player.model.memdiff_sum = player.model.memdiff_sum.detach()

            # Reset memory for models with memory when starting new batch
            if hasattr(player.model, 'reset_memory'):
                player.model.reset_memory()

            if hasattr(shared_model, 'orthogonalize_conv4'):
                shared_model.orthogonalize_conv4()

            if args.save_model_steps > 0 and frames_total.value // args.save_model_steps > last_save and rank == 0:
                last_save = frames_total.value // args.save_model_steps
                log_dir_path = f"{args.log_dir}{args.experiment_name}/"
                os.makedirs(log_dir_path, exist_ok=True)
                torch.save(shared_model.state_dict(), f"{log_dir_path}model_{frames_total.value}.dat")

            # Save losses to CSV if monitoring is enabled
            if args.monitor_losses:
                batch_count += 1
                with open(loss_csv_path, 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow([
                        batch_count,
                        policy_loss.item(),
                        (0.5 * value_loss).item(),
                        kld_loss.item() if isinstance(kld_loss, torch.Tensor) else kld_loss,
                        restoration_loss.item() if isinstance(restoration_loss, torch.Tensor) else restoration_loss,
                        (0.5 * value_intrinsic_loss).item() if isinstance(value_intrinsic_loss, torch.Tensor) else 0.5 * value_intrinsic_loss,
                    ])
            elif args.monitor_cosine_const:
                batch_count += 1

            if args.monitor_cosine_const:
                with open(cosine_csv_path, 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    for step_idx, cosine_const in enumerate(cosine_const_values):
                        writer.writerow([batch_count, step_idx, cosine_const])

            player.clear_actions()
            steps_taken = step + 1 if player.done else num_steps
            frames_total.value += steps_taken
            if frames_total.value > args.total_steps_stop:
                break
    except KeyboardInterrupt:
        time.sleep(0.01)
        print("KeyboardInterrupt exception is caught")
    finally:
        print(f"train agent {rank} process finished")
