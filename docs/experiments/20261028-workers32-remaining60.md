# Remaining shared-input experiments with 32 workers

State: **SUBMITTED** on 2026-10-28. All six existing launchers completed successfully, with ten new IDs per receipt. At the observation below all sixty jobs were pending; training startup had not been observed.

The user requested the remaining six configurations after the latest thirty memdiff runs. Root treats this request and the persistent run parameters as new launch authority for 60 jobs: ten repeats per configuration, 32 workers, 16 allocated CPUs and a 72-hour limit. The separate ceiling is **248,832,000 CPU-seconds (69,120 CPU-hours)**. It does not reuse the previous series' released reservation.

## Scope and launch order

Each experiment token is `oracle_shared_future_intrinsic_shared_1worker_gamma_<gamma>_restoration_<restoration>_<date>`. The historical `1worker` text remains in names; the new configurations use `workers=32`.

| Order | Gamma token | Restoration token | Date token | Repeats |
| --- | --- | --- | --- | --- |
| 1 | `0p9` | `0` | `20261016` | 10 |
| 2 | `0p9` | `0p9` | `20261016` | 10 |
| 3 | `0p9` | `0` | `20261010` | 10 |
| 4 | `0p9` | `0p9` | `20261010` | 10 |
| 5 | `0p9375` | `0` | `20261010` | 10 |
| 6 | `0p9375` | `0p9` | `20261010` | 10 |

The `20261016` tokens identify the repeats originally launched on October 19. They remain separate cohorts. The latest memdiff jobs 5543665–5543694, their results and unrelated jobs, including Jupyter, are outside this reset and launch.

## Protocol

The hypothesis is that the existing gamma series can be reproduced with 32 asynchronous training workers. The historical baseline used one worker with the same source family and other configuration parameters. The user authorized overwriting those old raw results under the same names; this launch does not promise a paired comparison with the old data.

Invariants are Pong, seed 1, rollout length 32, actor and critic input modes `shared`, `gamma_memory=0.875` inactive for those inputs, and the original model and remaining configuration parameters. Ten repeats with seed 1 measure asynchronous same-seed variability, not independent seed trials. Jobs request partition `hpc5-el7-3d`, 16 CPUs and 72 hours. The configured stop is 15,000,000 combined train-plus-evaluation wrapped steps; concurrent updates can overshoot it.

The existing notebook uses `reward_mean_10` against `frames_total`, including evaluation steps, with its inherited loading and interpolation defaults and a 2,000,000-frame inclusion cutoff. Its bands show standard deviation across runs, not confidence intervals. No scientific comparison is claimed at preparation.

## Deployment and release

Preserve each original remote snapshot's seventeen Python source files and environment JSON. The local `w_prev` source family must not replace this older shared-input source. The only runtime changes are `workers=1` to `workers=32` in the six configs and four to sixteen CPUs in the six runners; parallel launchers, source and environment bytes remain unchanged.

For experiment `T`, the snapshot is `/s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/<T>`. Before any reset, verify all sixty exact old receipt IDs are terminal, preserve and verify the small metadata archives, compare candidate files against the originals, and obtain fresh hash/preflight evidence and independent review. Results stay on the cluster.

The user authorized overwriting only these six cohorts under their existing names. Each launcher's three guarded paths are:

- `<snapshot>/run_workdirs`
- `<snapshot>/run_ids_<T>.txt`
- `/s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs/<T>`

The last path is the main repository's shared canonical log directory, **not** `<snapshot>/logs/<T>`. Verify all eighteen exact paths are absent, including dangling symlinks, after the authorized reset. Check deployed hashes before release.

Root reserves the new ceiling serially and releases the six existing `parallel_<T>.sh` launchers, each with explicit argument `10`, in the order above. Direct `sbatch` or ad hoc submission loops are not permitted. Reconcile the actual receipts and inspect active training output for progress and errors; Slurm `RUNNING` alone does not establish worker health.

The existing notebook cells for these six cohorts are relabeled for 32 workers without changing wrappers, settings, outputs or unrelated cells. The earlier [restart record](20261026-workers32-restart.md) remains dated history of preparation and the first thirty launches.

## Launch observation — 2026-10-28

All six existing `parallel_<T>.sh 10` launchers exited 0 in the planned order. Each raw receipt contains exactly ten new IDs:

| Date token | Gamma | Restoration | New job IDs |
| --- | --- | --- | --- |
| `20261016` | 0.9 | 0 | 5546723–5546732 |
| `20261016` | 0.9 | 0.9 | 5546733–5546742 |
| `20261010` | 0.9 | 0 | 5546743–5546752 |
| `20261010` | 0.9 | 0.9 | 5546753–5546762 |
| `20261010` | 0.9375 | 0 | 5546763–5546772 |
| `20261010` | 0.9375 | 0.9 | 5546773–5546782 |

Fresh `squeue` and parent-job `sacct` evidence from `fjord2` at **2026-10-28 15:47:48 UTC** accounts for all sixty jobs as **PENDING**, none RUNNING. Job 5546723 reported `Resources`; the other fifty-nine reported `Priority`. All sixty request sixteen CPUs and a three-day limit, with zero elapsed time and zero CPUTimeRAW. Training startup and worker health are not yet observable. Unrelated Jupyter job 5546694 remained RUNNING and was not modified.

Before submission, all sixty old receipt IDs were terminal: fifty-six COMPLETED and four NODE_FAIL (5539415–5539418). Existing small metadata archives at `restart_history/20261026_before_workers32` were verified. Only the eighteen exact guards listed above were removed, and only six configs and six runners were replaced. All six new 21-file deployment manifests passed (126 checks); each nineteen-file source/environment/parallel subset matches the old archive, and the twelve changed files match the reviewed candidates. All twelve scripts passed fresh `bash -n`. Candidate hashes also match the earlier successful parser/model preflight; that runtime smoke check was historical, not rerun on October 28. Immediately before each launch, the current deployment manifest and its identity were verified again.

Deployment manifest SHA256 values, in launch order:

- `20261016`, gamma 0.9/restoration 0: `36c3d1b6aeb05827f3fced06c867e5b8e16082bd58f35913de35c6ae9895aa4a`.
- `20261016`, gamma 0.9/restoration 0.9: `4d7ee033fbbaddb749dc2a670014e98b6d2bad37de6b869e370ebac904299300`.
- `20261010`, gamma 0.9/restoration 0: `3b3c849405099561b079d6ff2d65da364adb2e99387c9756f31f4a6c72908d62`.
- `20261010`, gamma 0.9/restoration 0.9: `1347c772a60bbea7c3f2f7f7727c699771f7e549a9f5e5241689c4c131214cd5`.
- `20261010`, gamma 0.9375/restoration 0: `ec16b4e2872420fe4b7e1a1d47f4c1661647e1ab985ecec5276da0e62dca8149`.
- `20261010`, gamma 0.9375/restoration 0.9: `aca17f9ab49f21eefe317f7bad7e5cc4eeb6e9ac9d86ed64078b3275c0f244ef`.

At this observation, root reconciled this series alone as CAP=248,832,000, USED=0, RESERVED=248,832,000 and AVAILABLE=0 CPU-seconds: **69,120 CPU-hours** reserved. The earlier thirty-job series is accounted separately; its released reservation was not reused as authority.

The final notebook SHA256 is `1c6b531035c107ad15d68f0a818fd491edb5605ac1d315a732ea7c6fc654649a`. Reversing exactly fourteen label changes and one note change restores the original notebook SHA, proving other bytes unchanged. Its selected eight code cells retain empty outputs and null execution counts; the notebook was not executed or uploaded.

No training progress, results completeness or learning quality is claimed for these pending jobs.
