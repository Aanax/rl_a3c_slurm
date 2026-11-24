# Normalized memdiff gamma grid — 2026-10-25

Status: all 30 jobs submitted once. At 2026-10-25 15:30:18 UTC on fjord2, the control and 0.9 conditions had 20 RUNNING jobs with initial counter progress; all ten 0.8-condition jobs were PENDING on AssocGrpCpuLimit. No retries or cancellations were made. This is an initial-health observation, not a performance result.

The user confirmed shared plus memdiff for every head, previous worker/seed settings, ten parallel repeats and three days. This means N=10 per condition, 30 jobs total, workers=1, seed=1, 4 allocated CPUs and 72 hours per job. Both actor_input_mode and critic_input_mode are concat_memdiff. Source inspection confirms that actor, extrinsic critic, intrinsic critic and future/restoration prediction head all receive shared features plus normalized memdiff; the intrinsic/restoration branches use the actor feature branch, identical to the critic input in this configuration.

Hypothesis: jointly changing gamma_memory and gamma_restoration changes Pong reward_mean_10 learning curves relative to the zero-discount control. This comparison cannot separate the effects of the two discounts. Baseline template: configs/run_config_oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0p9_20261016.ini. The within-grid control is gamma_memory=gamma_restoration=0 with the same memdiff modes as both treatments.

| Condition | gamma | gamma_memory | gamma_restoration |
|---|---:|---:|---:|
| Control | 0.9 | 0 | 0 |
| Treatment A | 0.9 | 0.9 | 0.9 |
| Treatment B | 0.9 | 0.8 | 0.8 |

Invariants: model A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic; restoration loss weight 1; PongNoFrameskip-v4; workers=1; seed=1; lr=0.0001; entropy=0; num_steps=32; hidden_size=1024; no checkpoint loading; advantage mode; all remaining baseline config fields unchanged. Both critics use gamma=0.9 and the existing intrinsic reward scaling remains unchanged. Runs 1–10 in each condition all use seed 1; parallel_id does not offset seed. These are same-seed repeats, not independent seed trials. No dataset split applies.

Stop on the existing total_steps_stop=15000000 rule or the Slurm walltime. This legacy counter includes training and evaluation wrapped steps and its > check may overshoot; it is not 15 million training steps or raw environment frames. No automatic retries, replacements, extra conditions or cancellation of existing jobs are authorized. Record requested, included and failed runs separately, with actual progress and termination reason.

Primary metric: existing reward_mean_10 curves. Notebook cells 50–52 and their common comparison use the existing wrappers, min_frames_in_log_to_use_it=2_000_000 and inherited interpolation/extrapolation defaults. Labels show seed 1 and included/10 requested runs. Across-run bands are np.std, not confidence intervals. Filtering can omit early failures; interpolated/extrapolated or filled curve segments cannot establish results outside observed coverage. No new analysis metric, custom grid or significance claim is introduced. Notebook cells are prepared but not executed or uploaded.

Identity: local project /Users/dartl0l/projects/rl_a3c_slurm, ref dev_memory_oracle, HEAD 5e123588c4cf1b958af7f4425a135616f36089d9 with preserved dirty/untracked artifacts. The reviewed w_prev/w normalized-memory implementation is included; model.py SHA256 is 0878fa9d84bce079c125a5acace5a0a840159222f35949c7bb58894f2587ccab. HEAD alone does not identify the executable source. Deployment must match the exact reviewed source/config/script hashes. Each experiment uses its own immutable snapshot under /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/<X>; no live remote source is overwritten. Old snapshots and outputs are preserved.

Experiment identifiers:
- oracle_shared_future_intrinsic_memdiff_both_1worker_gamma_0p9_memory_0_restoration_0_20261025
- oracle_shared_future_intrinsic_memdiff_both_1worker_gamma_0p9_memory_0p9_restoration_0p9_20261025
- oracle_shared_future_intrinsic_memdiff_both_1worker_gamma_0p9_memory_0p8_restoration_0p8_20261025

For each X: config configs/run_config_<X>.ini; launcher slurm_scripts/our/parallel_<X>.sh; runner slurm_scripts/our/run_one_run_<X>.sh; receipt <snapshot>/run_ids_<X>.txt; canonical reward logs /s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs/<X>/. Use the existing parallel launcher from its own isolated snapshot with an explicit argument 10. No direct sbatch or ad hoc submission loops are permitted.

## Initial reservation before launch

Budget scope is only these 30 new jobs, ten per condition. The user's 10-repeat/three-day instruction follows the explicit 8640 CPU-hour proposal and authorizes this ceiling. Each job requests 4 CPUs for at most 72 hours, or 288 allocated CPU-hours. Root serially reserved the complete series before releasing any launcher: CAP=8640 CPU-hours (31,104,000 CPU-seconds), USED=0, RESERVED=8640 CPU-hours, AVAILABLE=0. Per-job reservation is 288 CPU-hours (1,036,800 CPU-seconds). Pending/running jobs retain their remaining reservation. Reconcile actual parent CPUTimeRAW from fresh accounting after submission; release unused reservation only for exact terminal jobs. No automatic retries or replacement submissions are authorized. Historical budgets, old jobs and the existing Jupyter job are outside this series.

## Pre-launch verification record

Prior targeted source verification passed 18 tests and the standalone delta_t check on kiae/goarl_old. Source did not change afterward. All three new configs passed execution of the actual parser segment extracted from main.py, positional parallel_id=1, actual model construction and two finite-output forward passes each at 2026-10-25T15:14:05.983102Z. This did not exercise Atari or the full main/worker startup. Updated notebook/card static checks passed. Final snapshots each contain 21 reviewed runtime files and one DEPLOY_SHA256SUMS metadata manifest; all 63 runtime-file hashes matched the reviewed local files. Six launch scripts were identical to the hashes that passed bash -n. All nine receipt/workdir/canonical-output paths were absent including symlinks before release. Independent code review and experiment audit accepted these exact artifacts and checks before root released the three existing launchers sequentially with argument 10. No live remote checkout, previous outputs or unrelated jobs were changed; notebooks were not uploaded or executed.

## Launch observation — 2026-10-25 15:30:18 UTC

All three deployed parallel launchers exited 0 with explicit argument 10. Each corresponding receipt was read and contained exactly ten job IDs, in run order 1–10. Total submissions: 30, without reruns or cancellation.

| gamma_memory = gamma_restoration | Run 1–10 job IDs | Observed state |
|---|---|---|
| 0 | 5543355–5543364 | 10 RUNNING |
| 0.9 | 5543365–5543374 | 10 RUNNING |
| 0.8 | 5543375–5543384 | 10 PENDING, AssocGrpCpuLimit |

Absolute deployed snapshots:
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_memdiff_both_1worker_gamma_0p9_memory_0_restoration_0_20261025
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_memdiff_both_1worker_gamma_0p9_memory_0p9_restoration_0p9_20261025
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_memdiff_both_1worker_gamma_0p9_memory_0p8_restoration_0p8_20261025

Each snapshot contains its run_ids_<X>.txt receipt, immutable reviewed source/config/scripts and DEPLOY_SHA256SUMS. Runtime source identity remains HEAD 5e123588c4cf1b958af7f4425a135616f36089d9 plus the reviewed dirty/untracked content; source hashes in the deployed manifests, not HEAD alone, identify executable code. Model SHA256 remains 0878fa9d84bce079c125a5acace5a0a840159222f35949c7bb58894f2587ccab. Config SHA256 values for 0 / 0.9 / 0.8 are 7483e56c122cc5acd3bf21c3473c1e899745180bbb00672f131ac11629efd081 / ea32eb58f75ebdc213b4aefc4d7edcc9d6c6c8635db2756968cee0f4e30d70c5 / eb2e310b9c0e7542a661e2d5d18e5ba238452bd3549747a11b7bd0eefab48836.

All 20 running jobs had Slurm stdout/stderr, runner logs and Pong reward logs. Initial reward-log counters were 948–954; a bounded follow-up showed every running job advancing to 4493–4775. Episode reward was -21 at these early observations. No traceback, exception or error matches were found in the inspected runner/Slurm logs. This confirms initial counter progress only, not convergence or sustained three-day health. The pending jobs already have run_workdirs/1–10 and their directories, but no reward logs yet. Their queue reason is the association's group CPU limit; unrelated Jupyter job 5543327 was preserved. No result comparison across all three conditions is yet supported.

## Accounting reconciliation at the launch observation

Parent-only sacct -X with the supported Timelimit field reported 4 allocated CPUs, a 3-day limit, ElapsedRaw=100 and CPUTimeRAW=400 for each of the 20 running jobs; the ten pending jobs had CPUTimeRAW=0. Reported usage totals 8000 CPU-seconds (2.222222 CPU-hours). Accounting can lag the later queue observation.

Root reconciled the complete series serially: CAP=31,104,000 CPU-seconds, USED=8000, RESERVED=31,096,000, AVAILABLE=0. USED + RESERVED = CAP = 8640 CPU-hours. All 30 jobs remain nonterminal in this observation; pending jobs retain full reservations and no unused terminal-job reservation has been released. Future accounting should update exact parent usage and release unused amounts only when exact jobs terminate. No automatic retries, replacements or additional launches are authorized by this record.

Observation sources: the three deployed receipts; fresh squeue and parent-only sacct on kiae/fjord2; exact per-run logs under run_workdirs/<run_id>/mytask_logs and logs/<X>; final checksum manifests; bounded parser/model/static checks; independent code review and scientific experiment audit. Future scheduler state, final counters, termination reasons and performance remain unknown.
