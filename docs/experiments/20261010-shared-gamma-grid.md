# Shared actor/critic gamma grid — 2026-10-10

Status: 40 jobs submitted; at 2026-10-09T22:42:37Z, 10 jobs were running in the first variant (gamma=0.9, gamma_restoration=0), and 30 were pending with reason `AssocGrpCpuLimit`. Log observations at 2026-10-09T22:42:48–56Z showed all 10 running jobs had three episode metric records each (30 total), with increasing frames; their last two Time values advanced from 1:10–1:11 to 2:16–2:17. Latest rewards and means were -21, with episode lengths 756–761. None of the 10 jobs' stderr/stdout logs matched traceback, error, exception, killed, segfault, or finished-worker markers; only locale/Gym warnings were observed. This establishes initial activity, not convergence or future health. Pending jobs' health is unknown. No automatic retries, replacement runs, or exclusions. Report failed and incomplete runs alongside eligible-log counts; any relaunch requires separate authorization and budget.

## Hypothesis and baseline

Test how restoration and critic gamma affect Pong learning with a shared actor/critic representation. Gamma is a coupled intervention: it also scales intrinsic reward by `1 - gamma` (0.1 versus 0.0625), so this grid cannot isolate a discount-only effect.

Baseline: `configs/run_config_oracle_shared_future_intrinsic_concat_1worker_restoration_0_20261003.ini`, experiment `oracle_shared_future_intrinsic_concat_1worker_restoration_0_20261003`, supplied SHA-256 `22c73252a53b106c555cc8fe740f5cdc4f021fa2822eafc300e2f0f58dc1b457`.

Preparation identity: `/Users/dartl0l/projects/rl_a3c_slurm`, ref `dev_memory_oracle`, supplied HEAD `5e123588c4cf1b958af7f4425a135616f36089d9`, dirty workspace. Preserve all existing changes. No commit. Identity and hash have not been independently checked in this preparation.

## Variants and invariants

| Experiment | gamma | gamma_restoration |
| --- | --- | --- |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0_20261010 | 0.9 | 0.0 |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0p9_20261010 | 0.9 | 0.9 |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9375_restoration_0_20261010 | 0.9375 | 0.0 |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9375_restoration_0p9_20261010 | 0.9375 | 0.9 |

Only `experiment_name`, `actor_input_mode=shared`, `critic_input_mode=shared`, `gamma`, and `gamma_restoration` differ from the baseline. All other values remain identical, including inactive `gamma_memory=0.875`, `workers=1`, `env=PongNoFrameskip-v4`, and `model_type=A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic`. This preserves the Pong environment and model type while changing the input modes.

Seeds: `[1]`, repeated 10 times per variant; these are same-seed repeats, not independent seeds. No train/test split. Each launcher supports N=1..10, default 10; one worker per run. Preserve the existing snapshot launch protocol; submission occurs only through the launcher. Each variant needs its own snapshot root because the unchanged launchers reserve the shared `run_workdirs` path and refuse reuse.

## Metrics and stop rules

Compare `reward_mean_10` using existing repository aggregation and plotting wrappers in a separate appended section of `plot_trainings_oracle_result.ipynb`. Standard deviation describes same-seed dispersion, not a confidence interval. Use an explicit Pong log prefix and report eligible logs per variant, along with failed/incomplete runs. Missing directories, empty/header-only logs, and zero eligible logs must be guarded before aggregation to avoid EOF errors. Absent results are not evidence of performance.

Run eligibility threshold: 2,000,000 counter steps; this is not a plot endpoint. Plot the full observed common support across all eligible runs of present variants, excluding the first nine synthetic rolling fills and extrapolation. Logs are read from `/s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs`. Each log is copied into a temporary raw directory before scanning or parsing; temporary symlinks pass only eligible frozen copies to `get_mean_interpolated_stats_df_wrapper`, so both parser passes use the same bytes. Logs with any nonfinite `reward_mean_10` after the first nine warmup rows are explicitly skipped from plotting to prevent interior missing rewards being replaced by synthetic -21 values. `get_log_df` identifies finite observed reward bounds, and `draw_mean_with_std_wrapper` draws masked existing aggregate arrays with the existing 20-by-10 figure convention. Source logs are unchanged and temporary copies are not persisted. No custom plotting functions or changes to `graphics_utils` or training code. No chart is drawn without eligible data and at least two plotting points per present variant on common support.

Training stop: `total_steps_stop=15000000`. The counter stop uses `>` and may overshoot; the counter includes evaluation. Do not interpret the counter as training-only environment steps.

## Resources and acceptance

Approved series cap: 4 CPUs × 72 hours × 40 jobs = 11,520 CPU-hours (41,472,000 seconds). Root's current allocated CPU-time accounting snapshot immediately after launch: USED = 1,840 seconds (0.511111 CPU-hours); RESERVED = 41,470,160 seconds (11,519.488889 CPU-hours); AVAILABLE = 0. Exact observation UTC was not supplied; CPU-hour balances are rounded. All 40 jobs were submitted. The [series budget ledger](20261010-shared-gamma-grid-budget.md) records exact receipt IDs, launch UTCs, scheduler evidence, historical initial reservation, and current reconciliation. Pending jobs retain their full reservation while consuming zero CPU-time. This scope excludes the old concat series and is not a global budget total. Root releases unused reservation at completion, cancellation, or failure; any relaunch requires separate authorization and budget.

Scope: four new configs, four corresponding parallel launchers, four run_one runners, this card, and appended notebook cells only. Root/explorer verifies unused names. Independent review must cover the exact resulting revision with fresh checks; edits invalidate earlier evidence. Root assigned the runner; execution checks and submission are coordinated by root through that runner. This author is authorized only for bounded edits, including the new series budget ledger; this author performs no execution or launch.

Unrun checks for later authorized execution on kiae: parse all four configs through the real configuration parser; instantiate the shared-input model and exercise compatible actor/critic shapes; check launcher/run_one CLI handling for default N, bounds 1/10, invalid inputs, and one-worker propagation; verify snapshot identity and launcher-only submission; exercise notebook plotting with missing directories, empty/header-only logs, zero eligible logs, incomplete runs, and unequal observed support without synthetic rolling fills or extrapolation. These are behavioral checks, not tests mirroring config text. No commands, tests, program execution, spawning, launching, or commits were performed during preparation.
