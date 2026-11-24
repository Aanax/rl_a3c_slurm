# Memdiff grid: critic gamma 0.9375, 2026-10-31

State: **SUBMITTED** on 2026-10-31. The three existing launchers each submitted ten jobs successfully. At 12:52:11 UTC all thirty were pending; training startup and worker health had not been observed.

## Hypothesis and conditions

Compare the user-selected coupled memory/restoration discounts at critic gamma 0.9375 with the prior critic-gamma-0.9 memdiff family. This is an empirical comparison with no quality claim. Changing critic gamma also changes the oracle intrinsic-reward multiplier from `1 - 0.9 = 0.1` to `1 - 0.9375 = 0.0625`; the comparison therefore does not isolate critic discount alone. Memory and restoration gamma are coupled by user request, so their effects cannot be isolated independently.

All three conditions use `A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic`, with both `actor_input_mode` and `critic_input_mode` set to `concat_memdiff`. Each actor/critic head receives the shared representation concatenated with normalized memory difference. The source family remains unchanged.

| Experiment X | gamma_c | gamma_memory | gamma_restoration |
| --- | --- | --- | --- |
| oracle_shared_future_intrinsic_memdiff_both_32workers_gamma_0p9375_memory_0_restoration_0_20261031 | 0.9375 | 0 | 0 |
| oracle_shared_future_intrinsic_memdiff_both_32workers_gamma_0p9375_memory_0p9_restoration_0p9_20261031 | 0.9375 | 0.9 | 0.9 |
| oracle_shared_future_intrinsic_memdiff_both_32workers_gamma_0p9375_memory_0p9375_restoration_0p9375_20261031 | 0.9375 | 0.9375 | 0.9375 |

Each condition requests 10 asynchronous repetitions with seed 1 and 32 workers. These are same-seed repetitions, not independent seed trials. Preserve the existing PongNoFrameskip-v4 environment/preprocessing and train/evaluation behavior; no new data split is introduced. Invariants include rollout length 32, hidden size 1024, restoration-loss weight 1, CPU-only execution (`gpu_ids=-1`), 16 CPUs per job, partition `hpc5-el7-3d`, `goarl_old` activation and a 72-hour wall limit.

The existing `total_steps_stop=15000000` mechanism counts combined train/evaluation wrapped-environment steps, not raw frames. Its legacy greater-than comparison and concurrent workers can overshoot the threshold. Wall time provides the other stop limit. Do not change stopping behavior for this phase.

## Metrics and interpretation

The four new notebook cells use `name53/noent53` through `name55/noent55`, followed by one shared-axis comparison. They load canonical logs with the existing wrappers, `verbose=verbose` and `min_frames_in_log_to_use_it=2_000_000`. Other defaults are inherited, including `reward_mean_10`, 500 interpolation points, default reward -21, interpolation/extrapolation and NaN fill.

Plots show Frames versus Mean reward (last 10 episodes). Labels include all three gammas, seed 1, workers 32 and included/requested counts from `len(noentN[2])/10`. The comparison uses orange, green and blue. Its band is standard deviation across runs, not a confidence interval. Missing or short logs affect included counts; do not reinterpret same-seed variability as independent-seed uncertainty. No results or notebook outputs are claimed before execution.

## Budget and immutable inputs

The cap for this new phase is **124,416,000 CPU-seconds = 34,560 CPU-hours**, derived as `3 conditions × 10 repetitions × 16 CPUs × 72 hours`. This is a separate current request, independent of released budgets from earlier phases. Root must reserve USED+RESERVED serially before any submissions and reconcile actual reservations/spend afterward. Successful checks do not grant budget or launch authority.

Preparation project: `/Users/dartl0l/projects/rl_a3c_slurm`, branch `dev_memory_oracle`, recorded HEAD `5e123588c4cf1b958af7f4425a135616f36089d9`. The workspace is dirty and contains untracked files, so HEAD alone does not identify launch inputs. Preserve the current exact 17 Python source files and `configs/envs_config.json`; record their fresh hashes with the selected config, launcher and runner. Each isolated root must have a matching 21-file manifest and source-identity proof before launch.

For each X:

- New isolated snapshot root: `/s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs/<X>`.
- Canonical logs: `/s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs/<X>`.
- Guarded paths: snapshot-root `run_ids_<X>.txt`, snapshot-root `run_workdirs`, and the main-repository canonical-log path. Require all three to be absent, including dangling symlinks, and verify real root identities before launch. Preserve existing data.

## Required prelaunch sequence

- [x] Prepare three new configs and six scripts from the reviewed October 25 templates, changing only specified experiment/gamma/job-name values.
- [x] Insert three variant cells and one comparison before final empty notebook cell `ae6d7aa2`; preserve all existing cells, outputs and settings.
- [x] Obtain fresh parser/model/CLI checks for all three configs on kiae in `goarl_old`, six `bash -n` checks, notebook JSON/cell checks and byte-preservation evidence for pre-existing cells.
- [x] Obtain independent review of the exact asset revisions and fresh check evidence, including paths and output isolation. Subsequent edits invalidate affected checks and review.
- [x] Root verifies current launch authorization and serially reserves this phase's cap.
- [x] Targeted sync of the exact current source, environment config and each selected config/script triplet only. Do not upload results or the notebook.
- [x] Verify each 21-file manifest, source identity, real snapshot/canonical roots and absent guard paths before submission.
- [x] Root invokes the existing parallel script with count 10 once per condition: 30 jobs total. Preserve existing launcher semantics.
- [x] Recorded receipts and queue state; active-run health was not available because all thirty jobs were pending.

The previous nine series and Jupyter remain untouched. Do not reset or cancel them, clean old output, edit existing configs/source, commit or push as part of this launch. This document and the notebook remain local; the notebook was not executed or uploaded.

## Launch observation — 2026-10-31

Each existing `parallel_<X>.sh 10` exited 0 in order: memory/restoration 0, 0.9, 0.9375. Every raw receipt contained exactly ten ordered unique IDs matching its launcher output:

| gamma_c | gamma_memory = gamma_restoration | Job IDs | Observed state |
| --- | --- | --- | --- |
| 0.9375 | 0 | 5549080–5549089 | 10 PENDING, Resources |
| 0.9375 | 0.9 | 5549090–5549099 | 10 PENDING, Resources |
| 0.9375 | 0.9375 | 5549100–5549109 | 10 PENDING, Priority |

The fresh queue and explicit-ID parent accounting snapshot on kiae, user dartl0l, at **2026-10-31 12:52:11 UTC** accounted for all thirty IDs, with no new running jobs. Each requests sixteen CPUs and a three-day limit. CPUTimeRAW and elapsed time were zero. Root reconciled this phase alone as CAP=124,416,000, USED=0, RESERVED=124,416,000 and AVAILABLE=0 CPU-seconds (34,560 CPU-hours reserved). Earlier phases and their released budgets remain separate; no extra launches, retries or cancellations occurred.

## Exact inputs and verification

The existing w_prev source family was preserved. All eighteen common source/environment hashes matched both the reviewed local files and the actual earlier memdiff baseline. The nine new assets differed from the October 25 templates only in experiment/gamma identities and runner job names. Each deployed root contains the expected seventeen Python files, environment JSON, selected config, parallel script and runner, plus its `DEPLOY_SHA256SUMS` metadata file.

Deployment manifest SHA256 values:

- Memory/restoration 0: `54bca54c76882820d207584a7d692c6c788e90252b3f9f882f27c1134295d87e`.
- Memory/restoration 0.9: `1fd6363256ed1cb3e00006e2e5bc37ed6200a15742004c4ddd3d688d41606afd`.
- Memory/restoration 0.9375: `3c172d6647cf4567ee04f693302b47b7a56a8784719398f30190e4a261c67b15`.

All sixty-three expected deployment checks passed, each real root resolved to its approved new path, and all nine receipt/workdir/canonical-log guards were absent before submission. Immediately before each launcher, its manifest identity and all twenty-one file checks passed again. Six shell syntax checks passed. Independent review accepted the exact assets and final launch gate.

The disposable parser/model helper initially rejected the actual `config.read(sys.argv[1])` expression during its AST whitelist check, before any model check. Only its whitelist was corrected to include `ast.Expr`. The final helper SHA256 is `286b336691d99ae803ae44adcc7419ce557aa9319306e9cbc37e629061974219`. The corrected check passed once in `goarl_old`, Torch 1.6.0, using actual parser/CLI arguments and two finite CPU synthetic forwards per condition. It confirmed all requested gammas, workers=32, seed=1, head shapes and memdiff normalization state. This check did not run Atari or start thirty-two training workers; the helper was not deployed into the experiment roots.

Placement validation also caught nine new config/script copies in snapshot top levels and three new environment JSON copies under src instead of configs. Each misplaced file was matched to its approved hash, copied to the correct location, and only those twelve known duplicate files were removed. Final checks confirmed all twelve stray paths absent and all sixty-three correct paths matched. No old source, config, output directory or result was removed or replaced.

The prepared notebook SHA256 was `e5eb19bdfb089a96eaa1a460de5e027dacde52d8859c1f7a9cf22e91752239c6`. Removing only the four newly inserted cells in memory restored the pre-edit SHA256 `a6c23f221f9711d4ee59cec25bce07b6d8040f44b1f27bb8271745429f31bfa7`, proving the prior sixty cells, their outputs and global metadata were preserved. All sixty-four cell IDs are unique and the four new cells have null execution counts and empty outputs.

At the recorded observation all new jobs were pending. Training progress, worker health, result completeness and learning quality are not yet established.
