# Shared gamma repeat — 2026-10-16

Status: 20 jobs submitted on 2026-10-19; at 2026-10-19T20:00:36Z all 20 were RUNNING with initial episode output.

Repeat the two 2026-10-10 shared-only conditions with gamma=0.9 and gamma_restoration=0 or 0.9 under fresh experiment names dated 20261016. Hypothesis: repeat-run reward trajectories reproduce the previous conditions under unchanged settings. Baselines are the corresponding 20261010 experiments. Keep one shared encoder before all heads, workers=1, seed=1, load=False, 15,000,000 counter-step stop and all other training settings unchanged. Ten repeats per condition are proposed; these are same-seed repeats, not independent seeds. No data split applies. Primary metric is reward_mean_10, plotted with existing notebook wrappers and min_frames_in_log_to_use_it=2_000_000. Gamma also scales intrinsic reward by 1-gamma. No automatic retries or exclusions. Each launcher uses an isolated new snapshot and preserves all old configs, receipts and results. Stop on the configured counter rule or Slurm limit; inspect exact job logs if workers fail.

Initial reservation before launch

Budget scope is only these twenty new jobs, ten per condition: 4 allocated CPUs × 72 hours × 20 = 5,760 allocated CPU-hours (20,736,000 CPU-seconds). The user approved this new-series ceiling and launch on 2026-10-19. Root reserves the complete series serially before either launcher is released: USED=0, RESERVED=5,760 CPU-hours, AVAILABLE=0. Reservation per job is 288 CPU-hours. Pending jobs retain their reservation. After launch, reconcile exact parent CPUTimeRAW seconds from fresh Slurm accounting and subtract used seconds from the reservation without changing the ceiling. Release unused reservation only when an exact job completes, fails or is cancelled; no automatic retries or replacements. This ledger excludes the old forty-job series and all unrelated jobs.

Notebook cells follow the existing literal name/noent loading, per-run drawing and common-axis comparison pattern. They are not executed as requested. Independent review and fresh deployment checks are required before launch.

## Launch receipt and initial accounting

Both existing parallel launchers completed successfully on fjord2 with N=10, using the reviewed 20261016 snapshot artifacts. For gamma=0.9 and gamma_restoration=0, runs 1–10 map in order to parent jobs 5539415–5539424. For gamma_restoration=0.9, runs 1–10 map in order to parent jobs 5539425–5539434. Exact receipts are run_ids_<experiment>.txt in each isolated snapshot under /s/ls4/users/dartl0l/goarl/rl_a3c_slurm_runs. No old experiment was changed or cancelled.

At 2026-10-19T20:00:36Z, all twenty parent jobs were RUNNING with AllocCPUS=4. Parent-only sacct -X reported CPUTimeRAW=296 seconds per job in the restoration-0 batch and 244 seconds per job in the restoration-0.9 batch. Root reconciles this observation serially: CAP=20,736,000 CPU-seconds; USED=5,400 CPU-seconds (1.5 CPU-hours); RESERVED=20,730,600 CPU-seconds (5,758.5 CPU-hours); AVAILABLE=0. USED+RESERVED equals CAP. No terminal jobs or reservation releases were observed. This is initial accounting, not final usage or current future authority.

All twenty runner logs contained initial episode output. Sampled last records showed reward -21 and frames_total 949–1141; sampled stdout/stderr tails showed startup and episodes without visible errors. This establishes initial activity, not sustained progress or convergence; complete error-history scans were not performed. An initial log probe used the wrong directory layout; the corrected probe used run_workdirs/<numeric-run-id>. No plotting, model tests, commits, result synchronization or automatic retries were performed.
