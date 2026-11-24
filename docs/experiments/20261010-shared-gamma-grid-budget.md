# Shared gamma grid series budget — 2026-10-10

Scope: only the four shared/shared variants in `20261010-shared-gamma-grid.md`. This ledger is a new-series reservation, not a global budget total. The old concat series is excluded; this authorization grants no authority over prior budgets.

Approval context: after the concrete four-variant plan of 10 seed-1 repeats per variant, 4 CPUs and 72 hours per job, and the budget question, the user explicitly requested `запускай`. Root authorized the series cap of 11,520 CPU-hours and serial reservation of all 40 jobs. Submission remains pending preflight and root release.

## Initial root budget declaration — before launch

CAP = 11,520 CPU-hours. USED = 0 CPU-hours. RESERVED = 11,520 CPU-hours. AVAILABLE = 0 CPU-hours. Initial state: no jobs launched. Status: reserved/unsubmitted.

Each job reserves 4 CPUs × 72 hours = 288 CPU-hours. All 40 jobs reserve 11,520 CPU-hours.

| Variant | N | CPU-hours per job | RESERVED CPU-hours | Submission status |
| --- | --- | --- | --- | --- |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0_20261010 | 10 | 288 | 2,880 | reserved/unsubmitted |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0p9_20261010 | 10 | 288 | 2,880 | reserved/unsubmitted |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9375_restoration_0_20261010 | 10 | 288 | 2,880 | reserved/unsubmitted |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9375_restoration_0p9_20261010 | 10 | 288 | 2,880 | reserved/unsubmitted |
| Total | 40 | 288 | 11,520 | reserved/unsubmitted |

## Reconciliation and submission control

Root coordinates submission and budget reconciliation. Track partial submissions with their exact variant, run ID, snapshot/revision, and returned job ID; do not blindly retry submissions. No automatic retries or replacement runs. Any relaunch requires separate authorization and budget.

Reconcile actual USED CPU-hours from `sacct` after jobs end. Release unused reservation at completion, cancellation, or failure, retaining actual usage and job identity in the reconciliation. No usage or release is inferred from this initial reservation.

This author update changes budget documentation and authorization prose only. It performs no commands, reads, tests, spawning, submission, or hash calculation. Root's runner computes hashes and supplies fresh preflight/execution evidence.

## Submission and reconciliation event

Root reports 40 jobs submitted on `fjord2` after all preflight checks and independent reviewer acceptance. All four launchers exited 0; hashes were verified after all preflight checks. No automatic retry occurred. The initial reservation above is historical; the current accounting snapshot below supersedes its USED and RESERVED balances.

Snapshot parent: `/s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs`. For each table token, the snapshot is `<snapshot parent>/<token>` and its receipt is `<snapshot parent>/<token>/run_ids_<token>.txt`.

| Token | Launch UTC | Exact receipt job IDs |
| --- | --- | --- |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0_20261010 | 2026-10-09T22:40:06Z | 5521343, 5521344, 5521345, 5521346, 5521347, 5521348, 5521349, 5521350, 5521351, 5521352 |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0p9_20261010 | 2026-10-09T22:40:19Z | 5521357, 5521358, 5521359, 5521360, 5521361, 5521362, 5521363, 5521364, 5521365, 5521366 |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9375_restoration_0_20261010 | 2026-10-09T22:40:31Z | 5521386, 5521387, 5521388, 5521389, 5521390, 5521391, 5521392, 5521393, 5521394, 5521395 |
| oracle_shared_future_intrinsic_shared_1worker_gamma_0p9375_restoration_0p9_20261010 | 2026-10-09T22:40:43Z | 5521397, 5521398, 5521399, 5521400, 5521401, 5521402, 5521403, 5521404, 5521405, 5521406 |

Scheduler observation immediately after launch; exact observation UTC was not supplied. Initial `squeue`: 10 running jobs in the first variant, elapsed 46 seconds; 30 pending jobs with reason `AssocGrpCpuLimit`. Root's `sacct` observation contains 40 parent rows: 10 running with `AllocCPUS=4` and `CPUTimeRAW=184` seconds each; 30 pending with 4 planned CPUs and `CPUTimeRAW=0`.

Current root serial accounting snapshot, in allocated CPU-time: CAP = 41,472,000 seconds (11,520 CPU-hours); USED = 1,840 seconds (0.511111 CPU-hours); RESERVED = 41,470,160 seconds (11,519.488889 CPU-hours); AVAILABLE = 0. Exact seconds satisfy USED + RESERVED = CAP; CPU-hour balances are rounded. Pending jobs have consumed zero CPU-time and retain their full reservation. This is an observation snapshot, not final usage.

Root will reconcile later usage and release unused reservation at completion, cancellation, or failure. Training health is pending a separate log reader; submission and scheduler state alone do not establish training health. This event updates local project documentation only; frozen remote snapshot artifacts remain unchanged. Root owns the memory record.

## Initial training health observation

Root reports scheduler state at 2026-10-09T22:42:37Z: 10 running jobs in `oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0_20261010` (gamma=0.9, gamma_restoration=0); 30 pending jobs with reason `AssocGrpCpuLimit`.

Log observations at 2026-10-09T22:42:48–56Z showed all 10 running jobs had three episode metric records each, 30 records total. The last two Time values advanced from 1:10–1:11 to 2:16–2:17, and frames increased for every run. Job ID = 5521342 + run number.

| Run | Job ID | Previous frames | Latest frames |
| --- | --- | --- | --- |
| 1 | 5521343 | 4751 | 8541 |
| 2 | 5521344 | 4779 | 8566 |
| 3 | 5521345 | 4839 | 8596 |
| 4 | 5521346 | 4718 | 8506 |
| 5 | 5521347 | 4782 | 8637 |
| 6 | 5521348 | 4840 | 8662 |
| 7 | 5521349 | 4806 | 8564 |
| 8 | 5521350 | 4746 | 8503 |
| 9 | 5521351 | 4535 | 8289 |
| 10 | 5521352 | 4724 | 8514 |

Latest rewards and means were -21; episode lengths were 756–761. None of the 10 jobs' stderr/stdout logs matched traceback, error, exception, killed, segfault, or finished-worker markers. Only locale/Gym warnings were observed.

These observations establish initial training activity, not convergence or future health. Pending jobs' health is unknown. No new `CPUTimeRAW` accounting was supplied by this health observation; the prior accounting snapshot of USED = 1,840 seconds and RESERVED = 41,470,160 seconds, with exact observation UTC unknown, remains unchanged.
