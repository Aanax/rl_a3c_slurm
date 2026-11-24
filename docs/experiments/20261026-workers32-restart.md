# Workers=32 restart — 2026-10-26

Status: all 30 authorized first-phase replacement jobs were submitted: ten per latest memdiff config, workers=32, seed=1, 16 CPUs and a 72-hour limit. At 2026-10-26 08:04:58 UTC on fjord2, jobs 5543665–5543669 were RUNNING and the other 25 were PENDING on AssocGrpCpuLimit. The six older configs remain prepared but were not reset or submitted in this phase. This is an initial-startup observation, not a training-performance result.

The user requested restarting every config launched from 10 October onward with workers=32, authorized replacing old results while retaining the same configuration and experiment names, and explicitly requested stopping current runs. Submit the three latest memdiff configs first, followed by the two configurations launched on 19 October and then the four launched on 10 October. Keep the two repeated October 19 conditions as separate cohorts; do not deduplicate them. Ten repeats per config gives 90 jobs. Filenames still contain the historical 1worker token by explicit same-name request; the effective replacement config value is workers=32. Notebook labels show workers=32 only for the three active memdiff cohorts, and workers=1 for the six deferred shared cohorts whose historical results remain.

## Conditions and identity

All conditions retain seed=1, PongNoFrameskip-v4, model A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic, restoration weight 1, no checkpoint loading, rollout length 32, advantage mode, a 15,000,000 legacy-counter stop and all other original flags. No dataset split applies. Same-seed repeats are not independent-seed trials. The existing critic gamma also scales intrinsic reward; its original value is preserved in each condition.

| Cohort | Critic gamma | Memory gamma | Restoration gamma | Input modes | Repeats |
|---|---:|---:|---:|---|---:|
| 10 October A | 0.9 | 0.875, inactive | 0 | shared/shared | 10 |
| 10 October B | 0.9 | 0.875, inactive | 0.9 | shared/shared | 10 |
| 10 October C | 0.9375 | 0.875, inactive | 0 | shared/shared | 10 |
| 10 October D | 0.9375 | 0.875, inactive | 0.9 | shared/shared | 10 |
| 19 October A, token dated 16 October | 0.9 | 0.875, inactive | 0 | shared/shared | 10 |
| 19 October B, token dated 16 October | 0.9 | 0.875, inactive | 0.9 | shared/shared | 10 |
| 25 October A | 0.9 | 0 | 0 | concat_memdiff/concat_memdiff | 10 |
| 25 October B | 0.9 | 0.9 | 0.9 | concat_memdiff/concat_memdiff | 10 |
| 25 October C | 0.9 | 0.8 | 0.8 | concat_memdiff/concat_memdiff | 10 |

Snapshot roots, in the table order:
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0_20261010
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0p9_20261010
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_shared_1worker_gamma_0p9375_restoration_0_20261010
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_shared_1worker_gamma_0p9375_restoration_0p9_20261010
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0_20261016
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0p9_20261016
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_memdiff_both_1worker_gamma_0p9_memory_0_restoration_0_20261025
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_memdiff_both_1worker_gamma_0p9_memory_0p9_restoration_0p9_20261025
- /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/oracle_shared_future_intrinsic_memdiff_both_1worker_gamma_0p9_memory_0p8_restoration_0p8_20261025

For each snapshot basename X, preserve configs/run_config_<X>.ini, slurm_scripts/our/parallel_<X>.sh and slurm_scripts/our/run_one_run_<X>.sh. Only workers=1 to workers=32 changes in the nine configs, and only cpus-per-task=4 to 16 changes in the nine runners. Parallel launcher logic and all source files remain unchanged. Source preservation is per original cohort: the first six use the pre-w_prev source, model SHA256 cdb069a4d64411edc8b02ce1e96fb1d49e5ace7a0902e712d471b25e84b33a51; the three memdiff cohorts use w_prev normalized memory, model SHA256 0878fa9d84bce079c125a5acace5a0a840159222f35949c7bb58894f2587ccab. Each family has 17 source files plus env config; six older roots match one another byte-for-byte, three newer roots match one another, and the only cross-family source differences are eval.py, model.py, player_util.py and train.py. Do not copy current workspace source over the older snapshots. Local ref is dev_memory_oracle, HEAD 5e123588c4cf1b958af7f4425a135616f36089d9 with preserved dirty/untracked artifacts; exact manifests, not HEAD alone, identify runtime code.

## Stop and historical accounting

OPS freshly read all nine receipts, 90 parent jobs. At 2026-10-25 21:09:37 UTC on fjord2, exact-ID scancel had completed for the only 30 nonterminal selected jobs, 5543355–5543384. All 30 are CANCELLED by 1567: twenty previously running, ten previously pending. The other 60 were already terminal: the October 10 group has 40 COMPLETED jobs; the October 19 group has 16 COMPLETED and four NODE_FAIL. No selected old job remains active. Unrelated Jupyter job 5543327, allocated 56 CPUs, was preserved. Terminal scheduler status alone is not proof that historical training succeeded.

| Old budget scope | CAP CPU-seconds | Final CPUTimeRAW seconds | RESERVED | Unused released seconds |
|---|---:|---:|---:|---:|
| 10 October, 40 jobs | 41472000 | 26563028 | 0 | 14908972 |
| 19 October, 20 jobs | 20736000 | 13139972 | 0 | 7596028 |
| 25 October, 30 jobs | 31104000 | 1638240 | 0 | 29465760 |
| Total | 93312000 | 41341240 | 0 | 51970760 |

These final parent-only sacct figures settle the three old reservations. Historical unused amounts do not authorize new jobs. Old job IDs remain recoverable from the original launch records and the archived receipts.

## Reuse and output reset

User authorization explicitly permits overwriting these nine historical result sets and reusing their names. Before any reset, OPS created restart_history/20261026_before_workers32 inside each snapshot: original receipt, workers=1 config, CPU=4 runner, parallel launcher and a fresh 21-runtime-file checksum manifest. The three memdiff roots also archive their old DEPLOY_SHA256SUMS. All copies compared byte-identical and all 189 old runtime-file checksum checks passed. No large training outputs were backed up.

The current reset/deployment release covers only the three latest memdiff cohorts; the other six outputs and guards remain unchanged.

Before root releases a replacement launcher, verify selected old jobs remain terminal and reset only the corresponding snapshot/run_workdirs, canonical /s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs/<X> directory and main run_ids_<X>.txt guard/receipt. Preserve restart_history, all source files, env config, snapshot parents and unrelated jobs/files. Upload only the reviewed config and runner replacements, leave parallel scripts unchanged, refresh DEPLOY_SHA256SUMS and verify the resulting runtime identities and free output paths. Once submitted, the replacement runtime files are immutable again. Record old-to-new receipt/job mappings under restart epoch 20261026. Do not mix old and new results. No automatic retries or replacements are authorized.

## Resources and new budget gate

Fresh partition inspection found ten nodes in hpc5-el7-3d with 16 CPUs each. A single-node 32-CPU request cannot fit there. The prepared proposal therefore requests 16 CPUs per job, CPU-only, for at most 72 hours; 32 training processes plus evaluation share those CPUs. No throughput gain is assumed.

Each job has a ceiling of 1152 allocated CPU-hours, or 4147200 CPU-seconds. The user selected the first 30 latest memdiff jobs, authorizing 34560 CPU-hours (124416000 CPU-seconds). Root serially reserved the complete phase before any launcher release: CAP=124416000 CPU-seconds, USED=0, RESERVED=124416000, AVAILABLE=0. All ninety jobs across nine prepared configs would require a separate total ceiling of 103680 CPU-hours, which is not authorized by this first-phase choice. Historical released reservations are not new authority. Pending and running jobs retain their remaining reservation; reconcile exact parent CPUTimeRAW after submission and release unused amounts only for terminal jobs. Concurrency remains subject to scheduler limits, including the association group CPU limit.

## Verification, metrics and release

Local reverse-hash checks establish exactly nine config worker edits, nine runner CPU edits and nine unchanged parallel scripts. Two isolated remote TEMP families preserve original cohort source bytes. All 27 candidate configs/scripts matched staged hashes; bash -n passed on all 18 scripts. In goarl_old, the actual main.py parser segment parsed all nine configs with workers=32, seed=1 and parallel_id=1. Each actual cohort-local model completed two finite-output forward passes; shared inputs left memdiff_count=0, the three memdiff variants reached count=2 with the expected recurrent weights. Output tensor shapes were reported. These checks did not spawn 32 workers, construct Atari or run the full training loop; verify actual startup/rank activity, counter progress and errors after submission.

Existing notebook code for the nine conditions and their three comparisons is retained. Six labels for the three active memdiff conditions and their comparison say workers=32. Fourteen labels for the six deferred shared cohorts and their two comparisons say workers=1, and the adjacent shared-series note describes one worker, because their preserved canonical results are still from the old one-worker runs. Counts remain 10 and seed remains 1. Only the twelve previously selected code cells had stale outputs and execution counts cleared; unrelated cells and notebook metadata were preserved by an authored CAS-guarded helper. Notebook JSON and the twelve selected cell sources are checked after the scope correction; the final notebook SHA256 is 7e823f7769fb3b069def800ae5bb7a1c37d4515424e209fd393aea11a780631e. No notebook execution or upload occurred.

Metric remains reward_mean_10 with the existing wrappers/defaults, min_frames_in_log_to_use_it=2_000_000 and Frames axes. The counter includes training and evaluation wrapped steps and the >15-million stop can overshoot, especially with 32 workers; it is not raw Atari frames. Bands are across-run np.std, not confidence intervals. Preserve requested/included/failed counts and observe actual final counters and termination reasons. Overwriting old outcomes prevents a justified one-versus-32-worker performance comparison unless suitable historical evidence survives; increased CPU allocation also changes the execution setup. No speedup, improvement, significance or winner claim is established.

Independent exact-artifact review and scientific audit accepted preparation. The current user instruction authorizes the first 30 jobs and the corresponding budget is fully reserved. Before submission, verify final deployed runtime hashes and cleared output paths for ONLY table rows 7, 8 and 9; preserve the other six snapshots and their results/receipts. Launch these three existing parallel_<X>.sh scripts sequentially with explicit argument 10. Never submit with direct sbatch or an ad hoc loop. After release, record exact new receipt IDs, initial worker/rank activity, counter progress, errors, scheduler state and accounting. The other six configs require a later explicit launch/budget release. Submission and initial-health evidence for the first 30 jobs is recorded below; future scheduler state, final counters and performance remain unknown.

## First-30 launch observation — 2026-10-26 08:04:58 UTC

Only table rows 7–9 were released, with explicit argument 10 to each existing deployed parallel launcher. All three successful launchers exited 0 and their new main receipts were read with exactly ten raw job IDs each, in run order 1–10.

| gamma_memory = gamma_restoration | Old workers=1 job IDs | New workers=32 job IDs | Observed state |
|---|---|---|---|
| 0 | 5543355–5543364 | 5543665–5543674 | 5543665–5543669 RUNNING; remaining five PENDING |
| 0.9 | 5543365–5543374 | 5543675–5543684 | ten PENDING |
| 0.8 | 5543375–5543384 | 5543685–5543694 | ten PENDING |

All pending jobs reported AssocGrpCpuLimit. Running jobs had 16 allocated CPUs and a three-day limit. Jupyter 5543327 was preserved. No older-cohort jobs, automatic retries, replacement runs or extra experiments were submitted.

Final deployment preserved the original 17 source files, env config and unchanged parallel launcher in each selected snapshot. Only the reviewed workers32 configs and CPU16 runners were uploaded; each current 21-file DEPLOY_SHA256SUMS verified, 63/63 checks total. All six scripts passed bash -n. Archives, source/env, snapshot parents and all six older cohorts were preserved.

An initial launcher invocation refused before creating a receipt or submitting any job because historical shared canonical log directories still existed. The earlier operations had checked a snapshot-local log path rather than the actual shared /s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs/<X> path; that incorrect absence claim was discarded. Only the three authorized shared canonical directories were then removed. At 08:00:32 UTC, all nine actual launcher guard paths were verified absent including symlinks, queue evidence confirmed zero new submissions, and independent review/audit accepted the corrected release evidence. The guard refusal was not a failed training run or an additional submission.

Each of the five running jobs created 32 distinct losses_rank*.csv files. Their Pong reward logs advanced from 49 to 50 lines on one bounded follow-up around 08:05 UTC. No Traceback, Exception, Error, Killed, finished or exit markers matched the inspected stdout, stderr or runner logs. This establishes rank-output creation and initial episode-log progress; it does not establish sustained liveness of every worker or improved performance. The 25 pending jobs have no training-start evidence yet. Atari and 32-process startup were intentionally checked after submission, not claimed from the bounded model preflight.

Parent-only sacct -X at 08:04:58 UTC reported CPUTimeRAW=1760 and ElapsedRaw=110 for each of the five running jobs, with pending usage zero: 8800 allocated CPU-seconds observed. Root reconciled the first-phase ledger serially: CAP=124416000, USED=8800, RESERVED=124407200, AVAILABLE=0 CPU-seconds. USED + RESERVED = 34560 CPU-hours. All 30 jobs were nonterminal, so no reservation was released; pending jobs retain their full remaining allocation. Accounting may lag later logging. The older budgets remain separate and authorize no additional submission.

Runtime source/config/scripts are immutable again after submission. The new receipts and current manifests are also archived as small identity metadata under restart_history/20261026_workers32_first30 in each selected snapshot. Old workers1 metadata remains separately under restart_history/20261026_before_workers32. These metadata copies do not alter runtime files and contain no large training outputs. Exact manifest identities and the root-routed knowledge record preserve the restart epoch despite reused historical config names.

Source evidence: fresh receipts, corrected exact-path guard checks, current deployment manifests, scheduler and parent accounting on fjord2, and bounded per-run logs. Independent review and scientific audit accepted the deployed release and these limited observations. Future statuses, final counters, termination reasons and scientific results remain unknown.
