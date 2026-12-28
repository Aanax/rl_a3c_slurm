# RL A3C Pytorch: oracle agents with memory

A3C (Asynchronous Advantage Actor-Critic) on Atari games, CPU only.

[Глоссарий текущей реализации](GLOSSARY.md): архитектура, память, параметры gamma,
потери и канонические модули.

The active CLI supports the FutureShared OneLevel model and the TwoLevel model.
It also supports `A3CRules2378NoOracleNoSplitSharedDiff`, a direct-action A3C
with an external critic and no oracle, intrinsic critic or option policy.
Use `configs/run_config_one_level_pong_deterministic_20261222.ini` for the
PongDeterministic-v4 baseline with gamma 0.875. Evaluation saves its real
action/value arrays and omits absent intrinsic values and feature targets.
TwoLevel has two levels:

- **Level 2** chooses an *option* (a number `0 … num_options-1`) every step.
- **Level 1** chooses the *game action* every step. Its actor, both critics, and oracle 1 see the screen features `s1`,
  a **memory** (the normalized difference between `s1` and a discounted sum of earlier `s1`), and the current option.

In TwoLevel, each level has an actor, an external critic (game reward), an intrinsic critic (oracle reward)
and an oracle that guesses how its features will change. Both actors learn from their level's
intrinsic advantage. FutureShared OneLevel uses its external and intrinsic advantages together.
See [GLOSSARY.md](GLOSSARY.md) and the detailed comments in `src/loss/`.

Set `model_type = A3CRules2378OracleTwoLevelNonCompositeCritics` in a TwoLevel config
for independent external and intrinsic critic heads for each option at both
levels. Level one selects V_o(s) by option from heads with independent feature
weights and biases, without an option input. This scalar is used for critic
regression, actor/oracle baselines and bootstraps. Level two regresses the
selected option Q and uses policy-weighted values with detached probabilities
for baselines and bootstraps. Return formulas stay the same. This variant requires its own
checkpoints because its critic parameter shapes differ from the default model.

`A3CRules2378OracleTwoLevelNonCompositeCriticsL1` keeps the same independent
option heads at level one and uses one scalar head for each level-two critic
(external and intrinsic). Its option actor still chooses from `num_options`.
Select it with `configs/run_config_oracle_two_level_noncomposite_l1_20261222.ini`.
This config uses `PongDeterministic-v4`. Its `skip_rate=4` setting is retained,
while the project's `MaxAndSkipEnv` wrapper applies only to NoFrameskip IDs.
The baseline and the Dec19 `NonCompositeCritics` checkpoint schemas are preserved;
the L1 variant requires its own checkpoints.

L1 evaluation additionally saves `Vs_options.npy` and `Vs_intrinsic_options.npy`
with one column per option, computed in the same forward as the selected
scalar values. Existing scalar arrays and checkpoint parameters are preserved.
The standard critic visualization uses these columns when present, marks the
active option, keeps scalar L2 critics, and shows `softmax(Q22s)` as option
probabilities. Older evaluation files retain their existing three-panel view.

## Project Structure

- `src/`
  - `main.py` - reads the config, starts the test process and the training workers
  - `train.py` - public worker entry selecting the existing OneLevel or TwoLevel trainer
  - `trainer/`, `loss/` - shared training lifecycle and level-specific objectives
  - `test.py` - greedy game actions with latest weights; TwoLevel options remain sampled
  - `models/`, `agent/` - canonical networks and collectors with explicit feature memory
  - `model.py`, `player_util.py` - compatibility exports for canonical TwoLevel classes
  - `environment.py` - Atari wrappers (80x80 grayscale, normalized, frame skip, life = episode)
  - `shared_optim.py` - Adam with shared state for all workers
  - `utils.py` - logging, config reading, checkpoints
  - `eval.py` - plays a saved model and saves arrays for `draw_eval_gifs.py`
  - `draw_eval_gifs.py`, `plot_train_curves.py` - plots and videos
- `configs/`
  - `run_config_oracle_two_level_memory_h8_h64_n2.ini` - Pong, horizons 8 / 64, 2 options
  - `run_config_oracle_two_level_memory_pacman.ini` - MsPacman, horizons 4 / 16, 8 options
  - `envs_config.json` - per-game frame cropping
- `slurm_scripts/` - cluster job scripts
- `tests/` - `python -m unittest discover tests`

## Launching

Locally:
```bash
python src/main.py configs/run_config_oracle_two_level_memory_h8_h64_n2.ini 0
```
The second argument is the `parallel_id` that tells several runs of one config apart.

On the cluster, 5 runs:
```bash
bash slurm_scripts/our/parallel_oracle_two_level_memory_h8_h64_n2.sh 5 > job_ids.txt
python slurm_scripts/batch_cancel.py job_ids.txt   # to cancel them
```

## Configuration

| key | meaning |
| --- | --- |
| `gamma`, `gamma2` | discounts of level 1 and level 2 (horizon = 1 / (1 - gamma)) |
| `gamma_oracle`, `gamma_oracle2` | discounts of the oracle targets of level 1 and level 2 |
| `num_options` | number of options level 2 chooses from |
| `w_restoration_loss` | weight of the oracle losses |
| `num_steps` | steps per training batch |
| `workers` | number of training processes |
| `total_steps_stop` | stop after this many frames |

## Output

Everything goes to `logs/{experiment_name}/`:
- `{env}_log_{parallel_id}` - one line per finished game (reward, length, mean reward, frames)
- `models/p{parallel_id}/` - `latest_*.dat` and `best_*.dat` checkpoints
- `losses_rank{rank}.csv`, `cosine_const_rank{rank}.csv` - per-batch losses and oracle cosines
- `s_monitor_*.pkl` - `s1` of every step of some games

Game GIFs go to `gifs/{experiment_name}/`.

## References

Based on Asynchronous Methods for Deep Reinforcement Learning (Mnih et al., 2016)
