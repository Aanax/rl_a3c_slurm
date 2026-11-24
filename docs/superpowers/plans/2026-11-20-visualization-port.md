# Visualization Port Implementation Plan

> **For agentic workers:** Use the authorized inline implementation and existing ops/reviewer peers. Steps use checkbox syntax; no new agents or Git mutations.

**Goal:** Reuse donor `2129a2c7d14f9a2a9248aa1d4e4b9c599716d3f9` panel selection and intrinsic-value plots without breaking current single-level evaluation.

**Architecture:** Narrowly port visualization functions into the existing two scripts. Keep legacy output locations, reward/restored plots, model semantics and memory reset; load configured actor/critic routing before strict checkpoint loading. A whole-file transfer/rebase would import unrelated training changes and remove existing visualization behavior.

**Tech Stack:** Existing Python 3.7, Torch 1.6, NumPy, Matplotlib and imageio; no new dependencies.

**Spec:** Root's approved November 20 design, captured in the constraints and interfaces below.

## Global Constraints

- Edit only `src/eval.py`, `src/draw_eval_gifs.py`, focused tests and this documentation.
- Preserve dirty model/notebook/ablation configurations and tests exactly; no training, rebase, commit, stash or push.
- Model/check execution occurs only through ops on kiae/goarl_old; diagnostic RED precedes implementation, independent review precedes ordinary GREEN.
- Preserve existing MP4 filenames, direct output directory, CLI defaults and restored-frame support; raw logits remain labeled logits.

## Review Focus

- Configurations lacking routing keys must retain actor `concat` / critic `shared` defaults.
- Single-level A/B evaluation must not access a missing hierarchy class or invent absent metrics.
- Full models retain intrinsic values when present; memory reset must include both normalization weights.
- Missing optional arrays omit requested panels; legacy action/logit/reward/restored plots still work.
- Explicit panel names are validated and legends match available action columns.

### Task 1: Compatible evaluation and selectable panels

**Files:** modify the two scripts above; create `tests/test_visualization_port.py`.

**Interfaces:** retain `parse_args()`, `load_model_and_env(args)`, `run_evaluation(net, env, args)` and existing drawing signatures. Extend `create_action_gif(..., panels=None, actions='auto')`; port `normalize_panel_names`, `build_available_panels`, `select_panels` and optional intrinsic critic grouping. Add `--panels` and `--actions` without changing existing defaults/output paths. Optional metric files map to donor-compatible keys; restored-image and reward paths remain supported.

- [x] Write tests for routing/fallback and real A/B state-dictionary loading with a fake environment boundary; full-model intrinsic collection and memory-weight reset; optional panel selection/intrinsic arrays; existing reward/restored paths and output location.
- [x] Ops diagnostic RED: `python -m unittest discover -s tests -p test_visualization_port.py -v`; six expected feature failures, legacy output test passed. Evidence: `/private/tmp/rl_a3c_visualization_port_20261120/ops-checks.md`.
- [x] Make the minimal selective port, keeping current no-split and legacy hierarchy output handling, memory resets and existing rendering paths.
- [x] Independent review approved the exact working-tree diff, including the short/empty-frame fixes and the root-authorized old renderer fixture correction.
- [x] Ops verified the complete unittest suite with frozen-baseline regression enabled, standalone parser assertions, both CLI help entrypoints, and the synthetic rendering tests. No actual episode or scientific evaluation was run.

## Usage and verification status

For existing evaluation arrays, single-level A/B action panels can be rendered with:

```bash
python src/draw_eval_gifs.py EVAL_DIR --no-download --panels logits1 action --stop-idx 300
```

The existing direct output locations remain `EVAL_DIR/actions.mp4`, `EVAL_DIR/VS_short.mp4`, and, when image-shaped restored arrays exist, `EVAL_DIR/x_restoreds.mp4`. Missing optional panels are skipped. Available intrinsic/external critics, options and rewards populate the value plot; `logits1`/`logits2` display raw logits. Omitting `--panels` retains the available legacy logits/action panels without interactive prompts. No GIF format was added.

Reviewed source identities: `src/eval.py` SHA256 `8ce36a1db342ea7bfbf5ecb8c5d390f091044b6f2b2b14853391f18bd0adeb7f`; `src/draw_eval_gifs.py` `f274bf996d8113e8516c22fb2b0eb91ecc20af127e2324648564471f22d6dc64`; new test `84cfaf887c9e8cee101a5798da9be8b96fcba6c2a54fb44022cf565d7d2aff92`; corrected old fixture `708a30322d43a7d98b48c41202e37fc0d85dd3c49d432ca5bfc796ee2387a0c0`. The old fixture change only makes its renderer stub return a nonempty frame list, matching the real renderer API; its original call assertions remain intact.

Local identity: branch `dev_memory_oracle`, HEAD `4ab0226d820d00af436cb80d6a534ffffebbea7d` plus the reviewed uncommitted port. Ops used isolated kiae stage `/tmp/rl-a3c-visualization-port-20261120-ablation_ops` with Python 3.7 / Torch 1.6 in `goarl_old`; final local/stage source and test hashes matched. The protected model, current notebook, A/B configs and existing ablation regression test stayed unchanged.

Ordinary verification **PASSED**: `python -m unittest discover -s tests -p 'test_*.py' -v` ran 31 tests in 6.708 seconds, exit 0, no skips, with `RL_A3C_FROZEN_MODEL` pointing to the retained October 31 model. Standalone `tests/test_delta_t_mode.py`, `src/eval.py --help`, and `src/draw_eval_gifs.py --help` also exited 0; the drawing help exposes `--panels` and `--actions`. Synthetic arrays were rendered through Matplotlib in the unit tests; media writers were mocked. No real trained-checkpoint episode or GIF/video was generated, and no production run directory was changed.

The [ops verification record](/private/tmp/rl_a3c_visualization_port_20261120/ops-checks.md) retains exact commands, stage/input hashes, initial SSH/setup attempts, diagnostic RED results and final GREEN evidence. The missing routing/intrinsic/panel behavior, default 300-frame requests on two frames, empty frames, and restored-frame empty ranges were each observed before their fixes. After the interrupted SSH attempt, ops established that no check process remained before retrying; the later 31-test run supplies the final result. Root accepted the reviewed implementation and execution evidence. No further review or project test was required for this factual documentation update.
