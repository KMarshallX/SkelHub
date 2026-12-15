# Development Log

## 2026-12-15 17:23 AEST — docs(laplskel): mark `--sparse-guide-guard` as an optional experimental flag, disabled by default

- **What and why.** The 2026-12-15 factorial (`test_outputs/laplskel_sparse_guard_factorial_20261215_165725/RESULTS.md`) found the guard does not justify default use:
  - with the default thinning priority it helps mainly scans whose contraction did not settle, and does almost nothing on typical scans;
  - it shifts a junction along a one-voxel daughter on noisy H1 F08;
  - with `--thinning-edt-mode smoothed` it has no effect.
- **Files.**
  - `docs/algorithms.md`: the flag is stated as optional, experimental, disabled by default and not part of the standard method, with the evidence. The criteria bullets are re-indented under it.
  - `skelhub/cli/main.py`: the `--sparse-guide-guard` help text says the same.
- **Behaviour unchanged.** The default was already off (`config.py`: `sparse_guide_guard = False`). No algorithm code changed.
- **Tests.** `pytest tests -k laplskel`: 115 passed, 1 skipped (help order and CLI tests included).
- Suggested commit message: `docs(laplskel): mark --sparse-guide-guard as optional experimental, off by default`.

## 2026-12-15 11:00 AEST — laplskel: selectable thinning removal priority (`--thinning-edt-mode`, `--thinning-edt-sigma`)

- **What and why.** On scan 133, equal-EDT plateaus let single contracted nodes decide the thinning order, leaving many short spurious twigs. An offline diagnostic (`test_outputs/laplskel_sparse_guidance_guard_20261214/scan133/diagnosis/`) showed a Gaussian-smoothed EDT in the priority removes most of them. Two experimental modes are now selectable; `original` stays the default.
  - $D$ = foreground EDT (voxels), $\widetilde D_\sigma$ = `gaussian_filter(D, sigma)` over the whole padded EDT, $d_G$ = distance to the nearest guard-kept contracted node.
  - `original`: $(D, -d_G)$. `tiebreak`: $(D, \widetilde D_\sigma, -d_G)$, with $\widetilde D_\sigma$ rounded to 10 decimals. `smoothed`: $(\widetilde D_\sigma, -d_G)$.
  - The guard, auto-prune and the second fit keep the raw EDT. The mask and the contracted graph are untouched.
- **Default unchanged.** In `original` mode no smoothing is computed and the priority expression is the old one. The baseline job reproduces the stored 2026-12-14 scan 133 `dev_guard` skeleton, intermediate graph and final graph byte for byte. In all 104 arm runs, the contracted graph equals the baseline's.
- **Files.**
  - `refinement.py`: `THINNING_EDT_MODES`, `validate_thinning_edt`, the priority modes in `_thin_foreground` (smoothing after the guard; `smoothed` replaces the raw array, so at most one extra full-volume array exists), `refine_graph` options, a `Thinning priority:` log line (mode, voxels after thinning and pruning, smoothing, thinning and prune seconds), and fit seconds on the `Flow fit:` line.
  - `parallelisation.py`: options forwarded, plus a `Contraction time:` log line. The result tuple is unchanged.
  - `workflows.py`: options validated before any work.
  - `config.py`: `thinning_edt_mode` (default `original`) and `thinning_edt_sigma` (default None) fields. A smoothing mode requires a finite sigma > 0; `original` rejects a sigma.
  - `backend.py`: `backend_metadata["laplskel"]["thinning_priority"]` and one log line.
  - `cli/main.py`: `--thinning-edt-mode {original,tiebreak,smoothed}`, `--thinning-edt-sigma`.
  - `docs/algorithms.md`.
- **Evidence.** `test_outputs/laplskel_smoothed_edt_four_arm_20261215_105234/RESULTS.md`. Four configurations (tiebreak or smoothed, σ 0.6 or 1.0) plus a matched baseline. Five independent SLURM jobs on EPYC 7643, all on current `dev` with `--sparse-guide-guard --auto-prune --second_fitting`.
  - The preliminary scan 133 numbers are reproduced exactly. Short twigs: 60 → 15 / 13 / 9 / 1 (A06 / A10 / B06 / B10). Graph F1 at 0.5 mm: 0.856 → 0.938 / 0.936 / 0.944 / 0.956.
  - Scan 328: its one remaining twig is removed in every arm. B06 gives the best F1 (0.9834 → 0.9901). B10 loses a Bransby end (4.25 mm terminal retraction).
  - Noisy synthetic, 22 distinct inputs: every arm is worse. Graph F1 0.9938 → 0.9894 / 0.9865 / 0.9894 / 0.9831; 17–21 of 313 reference ends are lost; up to 0.43 mm of terminal retraction. Tiebreak gives no protection (A06 ≈ B06), because the smoothed key resolves almost every equal-EDT tie and so displaces the guide distance.
  - Decision: `original` stays the default. B06 is the best balance, as an opt-in for coarse CT only.
- **Tests.** New local `tests/test_laplskel_thinning_edt.py` (41 tests), and the help-order list in `tests/test_laplskel_backend.py` was updated. laplskel tests: 74 passed, 1 skipped before; 115 passed, 1 skipped after. `pytest tests`: 651 passed, 1 skipped.
- **Limitations.** Only two real scans, one of which did not converge in contraction. The smoothing modes retract genuine thin terminal branches on the 50 µm synthetic set. The modes are experimental and should not be used on thin-vessel data without validation.
- Suggested commit message: `feat(laplskel): selectable smoothed-EDT thinning priority (--thinning-edt-mode, --thinning-edt-sigma)`.

## 2026-12-14 18:40 AEST — laplskel: optional sparse guide guard for thinning (`--sparse-guide-guard`)

- **What and why.** Residual thin sheets at junctions and wall bumps leave isolated contracted nodes, which can steer the thinning tie-break into short spurious twigs. With the new opt-in flag, thinning ignores a contracted node when both hold: its fifth-nearest other node is farther than $\sqrt{2}\,\min(s)$ (physical units), and the mask EDT (voxel units) exceeds 2 in the 5×5×5 box around its rounded position. The second condition protects sparse nodes in thin branches and at tips. Only the tie-break distance changes. The EDT priority, simple-point deletion, endpoint retention, auto-prune, second fit, contracted graph and `--graph_original` export are unchanged.
- **Default unchanged.** The flag is off by default. Guard-off reruns of 25 saved runs were byte-identical.
- **Files.**
  - `refinement.py`: new `filter_sparse_guides` helper. It reuses the EDT thinning already computes, evaluates the box only for sparse nodes, in chunks, and clips at image borders. `_thin_foreground` and `refine_graph` take the option and a diagnostics dict.
  - `parallelisation.py`: the per-component result gains the guard report at index 6, so the intermediate graph moves to 7 and 8.
  - `workflows.py`: new tuple indices and the option.
  - `backend.py`: `backend_metadata["laplskel"]["sparse_guide_guard"]` holds guide, sparse, protected and excluded counts, fallbacks and seconds.
  - `config.py`: `sparse_guide_guard` field.
  - `cli/main.py`: `--sparse-guide-guard`.
  - `docs/algorithms.md`.
- **Edge cases.** With fewer than 6 nodes, or if all nodes would be excluded, the original guidance is used. Duplicate coordinates count as neighbours.
- **Evidence** (`test_outputs/laplskel_sparse_guidance_guard_20261214/RESULTS.md`). Runs used `e66b51a` (`--fork_objective both`) plus the same patch, through the CLI, on the baseline CPU types.
  - Scan 328: tips 17 → 14, short unmatched twigs 5 → 2, Bransby F1 0.98035 → 0.98390, ends 11/11.
  - 22 distinct noisy synthetic inputs: graph F1 0.99352 → 0.99423, voxel F1 0.99268 → 0.99319, ends 312 → 313 of 313, no tips lost.
  - Worst case: H1F12, graph −0.00096, voxel −0.00036, from one junction voxel moving by one voxel.
  - All values equal the preliminary offline experiment.
- **Limitations.**
  - Thresholds were set on scan 328 and F08, the same data used for validation.
  - There is one real scan.
  - One scan 328 twig survives.
  - The guard can move junction voxels by one voxel.
- **Tests.** New `tests/test_laplskel_guide_guard.py` (19 tests); the backend help-order test and component stub were updated. `pytest tests`: 610 passed, 1 skipped.
- Suggested commit message: `feat(laplskel): optional sparse guide guard for the thinning tie-break`.

## 2026-12-14 13:00 AEST — laplskel: fork-local EDT relaxation replaces the retention term at forks

- **What and why.** The extra low-EDT retention penalty holds nodes near the wall, including those in the crotch between daughter vessels, and so helps sheets persist at forks. Reliable forks are now always detected once the first contraction settles. Inside them the multiplier $\exp(\beta/(d+\delta))$ becomes $\exp((1-a_i)\beta/(d+\delta))$, with $a_i$ tapering from 1 in the fork interior to 0 at its boundary, and contraction continues. This is the retention part of the fork-aware objective on `dev-obj-backup261214` (`--fork_objective edt`), without the fork pull term. It was first added as an opt-in flag; at the user's request the flag was removed so the new term replaces the upstream one.
- **Behaviour change.** Default laplskel output changes for every component where a fork is accepted. Components with no accepted fork, components of at most three voxels, and runs with `--beta_edt 0` give the same output as before.
- **Files.**
  - Added `skelhub/algorithms/laplskel/forks.py`: detector, `ForkRelaxation` settings, `taper`, `fork_weights`.
  - Modified `contraction.py`: `edt_retention_multiplier`, activation at the upstream stop, fork-node stop rule. The `fork_relaxation` argument stays optional because the second fit reuses this routine without it.
  - Modified `parallelisation.py`: fixed `FORK_RELAXATION` settings passed to the first contraction (skipped when `beta_edt` is 0), per-component report and JSON log line. The result tuple gains the report at index 5, so the intermediate graph moves to 6 and 7.
  - Modified `workflows.py` (new tuple indices), `backend.py` (`backend_metadata["laplskel"]["fork_edt_relaxation"]` and one log line), `docs/algorithms.md`. No config field or CLI option.
  - Local tests: new `tests/test_laplskel_fork_relaxation.py` (11 tests; the pipeline comparisons patch `FORK_RELAXATION` to None to get the upstream term); `tests/test_laplskel_forks.py` skips unless the backup branch's API is present; the help-order test accepts either branch's options.
- **Decisions.**
  - Detector settings are fixed defaults, not user options.
  - The detector code equals the backup branch's.
  - With the flag still in place, the dev implementation reproduced the backup branch's `--fork_objective edt` outputs byte for byte (noisy H1 F08, H2 F10) and, with the flag off, the saved `--auto-prune` arm (noisy H1 F06). After the flag was removed, a default run on noisy H2 F10 again matched the `edt` outputs byte for byte. So earlier results transfer.
- **Evidence** (`test_outputs/laplskel_two_rule_prune_20261210/retention_edt_20261214/RESULTS.md`):
  - Noisy H1/H2 F08–F10: graph F1 at 50 µm +0.0006, voxel F1 at 1 voxel −0.0008, no endpoint changes.
  - ImageCAS-X scan 328: tips 19 → 14, short unmatched tips 7 → 2, all Bransby ends kept, Bransby F1 0.9807 → 0.9823.
  - Over all 22 distinct noisy inputs (`new_obj_avoiding_sheets_20261211/RESULTS.md`): mean F1 change within ±0.0003; spanning edges at accepted forks rose from 90 to 186.
- **Limitations.**
  - No activation if the flow reaches `--max_iter`.
  - The extra iterations also move nodes outside forks a little.
  - Run time rises by a median of about 27 % on synthetic.
  - The central fork's sheet on scan 328 barely changed.
  - Evidence is one real scan plus synthetic data, now applied by default.
  - The upstream retention term is no longer reachable from the CLI or config.
- **Tests.** `pytest tests`: 591 passed, 1 skipped (the backup branch's fork-objective tests). The backend test stub now returns the real component tuple, with the fork report at index 5.
- Suggested commit message: `feat(laplskel)!: fork-local EDT relaxation replaces the retention term at forks`.

## 2026-12-10 18:15 AEST — Measure the turn through both longer branches end to end

- Updated `laplskel/pruning.py`, `docs/algorithms.md` and the local pruning regression tests. Rule 2 now takes each longer branch's direction from the candidate junction to its next junction or endpoint, in physical coordinates. The twig keeps its previous short measurement window. A strongly curved branch can have a different direction near the junction than its end-to-end direction.
- A CLI rerun on noisy F01 removed the verified spur and returned two endpoints. On the stored voxel skeleton for ImageCAS-X scan 133, this removed 11 of the 78 labelled stubs and kept all matched tips. With the earlier window it removed five.
- On the 22 distinct clean synthetic inputs, just one voxel was pruned, on H1 F12. Its tip was 38 voxels from the nearest reference endpoint. These are checks of this pruning rule on the stored masks and skeletons.
- Verification: all 580 local tests passed.
- Suggested commit message: `fix(laplskel): use whole neighbour branches for pruning angles`.

## 2026-12-10 18:04 AEST — Optional laplskel twig pruning

- Added `--auto-prune` to the laplskel CLI and config. The backend, workflows and component workers forward it to refinement. The new `pruning.py` measures twig overlap and turns on the voxel graph before fitting. The NIfTI and final graph share the same retained nodes.
- The rule uses a strict 80% overlap cutoff, two longer neighbours and a strictly smaller turn through those neighbours. The shared angle window is capped at two minimum voxel spacings. There is no tip-support veto. Decisions use the original graph, and deleting the selected voxels must preserve digital topology.
- Updated `docs/algorithms.md` and local tests for CLI help, threshold boundaries, angle ties and removal. On the saved digital skeleton for ImageCAS-X scan 133, pruning removed 5 of the 78 labelled side stubs and retained all matched tips. On noisy synthetic F01, it kept the verified spur because the longer branches did not form the smallest turn. These spot checks do not establish cohort-wide performance.
- Verification: 579 local tests passed. The flagged F01 CLI runs with and without the second fit produced identical digital skeletons.
- Suggested commit message: `feat(laplskel): add optional terminal twig pruning`.

## 2026-11-23 18:40 AEST — `laplskel` backend: import upstream laplskel and verify arm T parity

- **What changed**:
  - New backend `laplskel` (`skelhub run --algorithm laplskel`). It is the Laplacian-flow pipeline from upstream laplskel: EDT-guided anisotropic contraction with containment, topology-preserving thinning, optional second fit, per-component processing and graph writing. The existing `laplacian` backend is unchanged and keeps its name.
  - Imported from the working tree of `Laplacian_Flow_Skeletonisation` on `dev-optimize`: commit `bed6b705993cc00b769aace077c4141561a5f0e6` plus its staged changes (`git diff --cached --no-color --no-ext-diff` SHA-256 `e8159bacbb55454c31b05b4e1ce63e975daf2b99ac302218bc2fa4c09970ae52`; no unstaged changes). No licence, notice or provenance files are shipped with the backend.
  - Six algorithm modules are copied byte-for-byte: `contraction`, `graph`, `medial`, `objects`, `refinement`, `utils`. Two have documented, non-numerical changes:
    - `parallelisation.py`: plain `joblib.Parallel` instead of the `tqdm_joblib` progress bar; same `n_jobs`, `batch_size` and task order. Optional quiet worker wrapper.
    - `workflows.py`: starts from an in-memory boolean mask (the old `nigsp` mask-loading boundary). Output-path checks are split out so they run first. The NIfTI is no longer written here.
  - Mask loading: SkelHub's reader rescales non-binary input, upstream keeps every non-zero voxel. The backend rebuilds the mask from the file the upstream way: `get_fdata()`, squeeze, 3D, `!= 0`. It first checks the `VolumeData` still matches the file, and warns with a voxel count when the rescaled view would differ.
  - CLI: `--verbose` now comes after backend options in `skelhub run --help`, for every backend. `skelhub run` builds the backend config before reading the input, so invalid options exit with status 2 and a one-line message instead of a traceback. This applies to every backend.
  - Packaging: `joblib>=1.3` added to dependencies; new extra `amg = ["pyamg"]` for `--solver AMGCG`.
- **Why**: run laplskel through SkelHub's one interface without a sibling checkout or `PYTHONPATH`, and prove it reproduces upstream exactly.
- **Files**:
  - Added: `skelhub/algorithms/laplskel/` (`__init__.py`, `backend.py`, `config.py`, and the eight ported modules).
  - Modified: `skelhub/algorithms/__init__.py`, `skelhub/cli/main.py`, `pyproject.toml`, `requirements.txt`, `README.md`, `docs/algorithms.md`, `docs/API.md`, `docs/architecture.md`, `docs/LOG.md`.
  - Tests (local only): `tests/test_laplskel_backend.py`, 38 tests.
- **Decisions and tradeoffs**:
  - Option names follow upstream (`--w_H`, `--dec_grid_size`); the config maps them to upstream's `w_H_base` and `min_edge_length`.
  - `--fit_w_H` / `--fit_w_H_medial` are `None` unless given. Giving either without `--second_fitting` is an error. With it, they default to 0.16 and 3.
  - `-o` keeps the framework rule: a path without a NIfTI suffix gets `.nii.gz` (upstream rejected it). So graph files (`.graphml` / `.npz`) can never clash with the NIfTI. They are still checked against each other and against `_coords.npz` sidecars.
  - An empty mask raises, as upstream, rather than returning an empty skeleton like other backends.
  - The mask check reads the input file twice more (SkelHub view and upstream view). This is small next to contraction time.
  - Upstream's own `laplskel` command is not copied.
- **Limitations and risks**:
  - Exact parity was shown on one machine and two numpy builds (2.4.2 base, 2.4.3 `tor-env`), single-threaded. Different BLAS/LAPACK builds or thread counts may change CG and eigen-solver bits and so the bytes.
  - Python warnings from worker processes (`--n_jobs` > 1 with several components) are not collected into `SkeletonResult.warnings`.
  - `--verbose` prints upstream progress to standard output. A custom `log` callback only gets SkelHub's summary lines.
  - AMGCG was not exercised: `pyamg` is not installed here. Its fallback to CG is upstream code.
  - The base environment's installed metadata still says skelhub `0.1.0` (stale editable install); the code runs from the working tree.
- **Validation**:
  - Standalone source first: the snapshot of the imported tree, run with its own CLI in `tor-env`, reproduces arm T of `flow_fitting_20261106` 12/12. NIfTI arrays and affines are identical; final and intermediate GraphML are byte-identical. So the source itself is a sound reference.
  - SkelHub acceptance run (`acceptance_20261123_183629`, code frozen and hashed first): 12/12 cases pass through the installed `skelhub run --algorithm laplskel ... --verbose`, with the spec's full option list and `OMP/OPENBLAS/MKL_NUM_THREADS=1`. All 12 runs exit 0. NIfTI arrays (uint8) and affines are identical to arm T; final and intermediate GraphML are byte-identical. Base Miniconda Python 3.11.5, numpy 2.4.2, scipy 1.17.1, nibabel 5.4.0, joblib 1.6.0. `PYTHONPATH` unset; `laplskel` and `nigsp` not importable. An earlier pre-check run gave the same 12/12.
  - Harness, source snapshot, per-case commands, environment, exit codes, NIfTI comparison and both GraphML hashes: `test_outputs/laplskel_integration_20261123/` (git-ignored).
- **Tests**:
  - Before the change: `pytest tests` 536 passed, 0 failed (no baseline failures).
  - After: 574 passed, 0 failed (536 existing + 38 new). New tests cover registration, help order, defaults, forwarding in any order, fit-weight rules, upstream validation, isolation from `laplacian`, NIfTI-only output, fitted vs unfitted graphs, independent and `.npz` outputs, clashes before computing, Python API vs CLI, in-memory volumes, an odd-valued mask, and byte parity with the standalone source on two fixtures. They also check that no sibling `laplskel` or `nigsp` is imported.
- **Suggested commit**: `feat(algorithms): add laplskel backend ported from upstream laplskel with arm T parity`

## 2026-11-09 17:20 AEST — `skelhub feature`: per-edge work on bounding boxes instead of the whole volume

- **What changed**:
  - Three steps scanned the whole volume repeatedly. Each now works only inside a small box:
    - **Anchoring** (keep the vessel pieces attached to an edge): it built a full-volume mask and ran connected-component labelling once per edge. It now uses each edge's own bounding box.
    - **Radius**: it compared the full volume against each edge's label to find its wall voxels. It now uses the same per-edge box.
    - **Flooding** of unlabeled regions: it built a full-volume mask once per region. It now uses each region's bounding box.
  - The boxes come from one pass of `scipy.ndimage.find_objects` (new helper `edge_label_boxes`).
  - Output is unchanged: CSVs are byte-identical, because:
    - every voxel of an edge (or region) lies inside its box, so its connected pieces are the same
    - wall voxels are visited in the same row-major order
    - the flood's priority-queue order is fully determined by its keys
- **Why**: on the full 480 × 380 × 270 volume, these steps cost about 0.7 s per edge per measurement space. Projected time was about 13 h for `post_mortem_skel_cleaned.graphml` (33,900 edges) and about 78 h for `post_mortem_skel.graphml` (202,429 edges).
- **Files**:
  - Modified: `skelhub/postprocessing/feature/assignment.py`, `skelhub/postprocessing/feature/measurement.py`
  - Tests (local only): `tests/test_feature.py` gains two cases. One checks that the edge boxes are exact. The other checks that cropped anchoring, flooding and radius match whole-volume reference copies of the old code on a random labelled volume.
- **Benchmarks** (same machine, single process):
  - Test cut (86 × 132 × 64, 1,285 edges): 18.6 s → 3.7 s. Cleaned graph (167 edges): 4.9 s → 2.6 s.
  - Full cleaned graph on the full volume (33,900 edges, 1.45M foreground voxels): 191 s, peak memory 2.3 GB. It was projected at about 13 h before. It was not run on the old code at this size, so equivalence there rests on the test cut and the reference tests.
- **Tests**:
  - `pytest tests`: 536 passed.
  - CSVs on the real test cut (original, original voxels-only, cleaned) are byte-identical to the pre-change code.
- **Remaining cost**: the nearest-sample step loops over foreground voxels in Python, about 37 µs per voxel per space. It now dominates on small inputs and takes about 2 min on the full volume. Not changed here.
- **Suggested commit**: `perf(feature): crop per-edge anchoring, radius and flood work to bounding boxes`

## 2026-11-09 16:25 AEST — `skelhub feature`: measure along `centerline_voxel_points`, add containment check and `--sampling`

- **What changed**:
  - Edge geometry is chosen once per graph: `centerline_voxel_points` when the graph has that attribute, otherwise `centerline_voxels` (the old behaviour).
    - Float paths must start and end at their two node positions (either order, within 1e-6 voxel). They are oriented node 1 → node 2. Missing or empty paths are errors.
  - New hard error: every node `voxel_pos` and every stored path entry must lie in a foreground voxel. It uses the `checker` cell rule (touching a set voxel's face, edge or corner counts).
    - With float points, `centerline_voxels` are not checked. A cleaned graph whose rounded voxel paths cut a corner therefore passes.
    - The old node bound check (voxel centres in `[0, shape − 1]`) is replaced by this rule. Example: a node at z = −0.006 is in voxel 0 and now passes.
  - Radius samples along float paths: each straight piece of length $L$ is split evenly into $\lceil L/s \rceil$ sub-pieces. The step $s$ comes from the new `-s/--sampling` (voxels, > 0, default 1). Samples lie on the polyline, are never written out, and node counts and degrees are unchanged.
    - `--sampling` on a graph with only `centerline_voxels` is an error.
  - Length with float points is the polyline length through the stored points. It does not depend on $s$.
  - The radius formula is unchanged: per-sample min/mean/max, averaged over the edge's samples.
  - Foreground anchoring uses the voxel cells touched by samples. An integer voxel touches only itself, so the fallback is unchanged.
  - Reporting:
    - The CLI summary line now always prints, with `geometry=...` and `sampling=... voxel`.
    - `--verbose` logs the geometry choice.
    - `FeatureExtractionResult` gains `geometry_attribute` and `sampling_step`.
    - CSV columns are unchanged.
  - The skeleton-voxel warning now applies only to `centerline_voxels`.
  - `scripts/run_featext.sh` gains `-s/--sampling`, passed to `skelhub feature` only when given.
- **Files**:
  - Added: `skelhub/postprocessing/feature/sampling.py`
  - Modified:
    - `skelhub/postprocessing/feature/models.py`: edge `path` replaces `centerline_voxels`; new geometry and sampling fields.
    - `skelhub/postprocessing/feature/graph.py`, `assignment.py`, `measurement.py`, `api.py`
    - `skelhub/api.py`, `skelhub/cli/main.py`, `scripts/run_featext.sh`
  - Tests (local only; `tests/` is git-ignored): new `tests/test_feature.py`; one new case in `tests/test_run_featext.py`.
  - Docs: `docs/postprocessing.md`, `docs/API.md`, `README.md`.
- **Decisions and tradeoffs**:
  - Image-space columns reuse the voxel-space samples, scaled by voxel size. Both column sets measure the same samples. With anisotropic voxels, the physical spacing of samples then depends on direction.
  - Containment reuses `checker.points_in_foreground_cells`, so `feature` and Check cannot disagree. The import is lazy: `skelhub.postprocessing` imports `feature`, and an eager import broke `python -m skelhub.postprocessing.checker` with a `runpy` warning.
  - Points between stored points are not containment-checked (the agreed pass rule).
- **Effect on results** (test cut of 30 whole foreground components; voxel units, medians):
  - Original Laplacian graph (2 points per edge, staircase voxel paths):
    - length 2.14 → 1.19, curveness 1.68 → 1.00
    - minRadius 0.50 → 1.05, avgRadius 1.26 → 1.43
    - NaN radii 150 → 154 of 1285 edges
  - Cleaned graph:
    - length 6.24 → 5.88
    - minRadius 0.57 → 0.99, avgRadius 1.41 → 1.30, maxRadius 1.90 → 1.60
  - Why: staircase voxel paths overstate length. Off-grid samples rarely coincide with a surface voxel, so the zero-distance minima behind minRadius = 0.5 disappear.
  - `-s 0.5` or `-s 2` instead of 1 moves median radius by 0.03–0.16 voxel; length is unchanged.
- **Tests**:
  - `pytest tests`: 534 passed. 14 of the 28 new feature tests fail on the old code.
  - Real data:
    - Graphs with only `centerline_voxels` give byte-identical CSVs to the old code.
    - Node CSVs are unchanged.
    - The cleaned graph's voxels-only copy now stops on its 3 corner-cutting voxels.
    - Full `post_mortem_skel.graphml` and `post_mortem_skel_cleaned.graphml` pass the load and containment check. The full measurement was not run: see the limitation below.
- **Limitations and risks**:
  - Pre-existing: foreground anchoring and radius scan the whole volume once per edge, so run time grows with volume size × edge count. A 480 × 380 × 270 volume with thousands of edges takes hours. Worth a separate fix.
  - Pre-existing: the per-region graphs under `separate_graphml/` are rejected for duplicate edge IDs ("Duplicate graph edge id: 9095"), whatever wrote them.
  - A float point exactly on a voxel face can anchor either neighbouring cell. This only affects which foreground component is kept for that edge.
- **Suggested commit**: `feat(feature): measure along centerline_voxel_points with foreground check and --sampling`

## 2026-11-08 22:43 AEST — Fix GUI crash after Clean / Check / Crop finish

- **What changed**:
  - Bug: finishing a Clean, Check or Crop job in `skelhub gui` could kill the app with `QObject: Cannot create children for a parent that is in a different thread` and a segfault.
  - Cause: these tabs passed their result handler as a `functools.partial`. PySide6 runs a partial or lambda on the thread that emits the signal (here the worker thread), so the handler wrote to a `QTextEdit` from a background thread. Only bound QObject methods are queued back to the GUI thread. EDT Heat, Evaluate and Export passed bound methods, so they were not affected.
  - Fix: `Window._launch` stores the success callback and connects the worker to a bound method, `_deliver_success`, which calls it on the GUI thread. Every caller is now safe whatever callable it passes. The stored callback is cleared in `_job_done`.
- **Files**:
  - Modified: `skelhub/gui/app.py`
  - Tests: `tests/test_gui_smoke.py` gains `test_launch_runs_partial_success_callback_on_gui_thread` (local only; `tests/` is git-ignored)
- **Assumptions**: Qt delivers queued signals from one sender in order, so the result reaches `_deliver_success` before `thread.finished` reaches `_job_done`.
- **Limitations**: `Worker.run` still calls the job's progress callback from the worker thread; that path only emits a signal, which is safe.
- **Tests**: the new test fails on the old code and passes with the fix; `pytest tests/test_gui_*.py`: 98 passed.
- **Suggested commit**: `fix(gui): run job success callbacks on the GUI thread`

## 2026-11-06 13:23 AEST — Evaluation v3: continuous GraphML evaluation in CLI, API and GUI (schema 3.0)

- **What changed**:
  - `skelhub evaluate`, `evaluate_prediction_path` and the GUI Evaluate tab now compare a **GraphML pair** as well as a NIfTI pair. The representation comes from the file extensions; mixed pairs are rejected.
  - Graphs are evaluated on their stored float polylines (`centerline_voxel_points`), in the voxel frame of a required **coordinate image** (header only). Nothing is rasterized, smoothed, snapped, pruned or reconnected.
  - New inputs:
    - CLI: `--coordinate-image`, `--coordinate-spatial-unit`, `--sample-step-um`
    - Python: `coordinate_image_path`, `coordinate_spatial_unit`, `sample_step_um`
    - Options that do not apply are rejected, not ignored: `--foreground*` / `--pred|ref-spatial-unit` with GraphML; the three new options with NIfTI.
  - Sampling: automatic $h = 0.1\min(s)$ or the custom step, used as given. Each segment is cut into $\lceil L/h \rceil$ equal intervals. Midpoints carry weight $L/n$; interval ends feed the maxima only.
  - Distances: exact nearest-segment distances (k-d tree on sub-pieces plus a provable search radius), in bounded chunks.
  - Metrics: length-weighted precision, recall and F1, with matched/unmatched lengths per direction; weighted means; P95 from the inverse weighted CDF; sampled Hausdorff $\widehat H$ with the bound $\widehat H \le H \le \widehat H + h/2$.
  - Graph topology from connectivity: $\beta_0 = C$, $\beta_1 = E - V + C$, $\beta_2 = 0$ (structural), $\chi = V - E$. Endpoints are degree-1 nodes (a self-loop adds 2).
  - Empty graphs follow the NIfTI statuses and scoring, keyed on positive edge length. `graph.<role>.state` (`no_nodes` / `no_curve_geometry` / `curve_geometry`), the warnings and the unavailable reasons tell the two kinds of empty graph apart.
  - The foreground EDT-sum agreement stays NIfTI-only (`null`, with a reason).
  - **Evaluation v3**, schema **3.0** (was 2.1):
    - major bump because 2.x fields that were always filled (voxel counts, `topology.connectivity`) are `null` in GraphML reports
    - new: `input_representation`, `graph` (coordinate image, sampling, per-graph summary), `topology.definition`, `*_length_um` coverage fields, `hausdorff_is_approximate`, `sampling_error_bound_um`, `hausdorff_upper_bound_um`
    - GraphML `metric_definitions` is `skelhub-graph-v1`; NIfTI fields keep their meanings and NIfTI stays `skelhub-voxel-v2`
  - GUI: both skeleton rows accept `.nii`, `.nii.gz` and `.graphml`.
    - Mixed pairs are explained and blocked before running.
    - Graph mode shows the coordinate-image row (with unit handling) and **Automatic / Custom** sampling with the resolved interval in µm. The mask rows are hidden, with a note.
    - Results show lengths instead of voxel counts, Ĥ with its upper bound, and graph topology/endpoint labels and help.
    - The coordinate image, its unit and the sampling settings join the freshness checks. JSON export is unchanged.
- **Files**:
  - Added:
    - `skelhub/evaluation/dispatch.py`: representation detection, mixed and option checks
    - `skelhub/evaluation/graph_inputs.py`: coordinate image, graph validation, µm segments
    - `skelhub/evaluation/graph_geometry.py`: sampling, distance index, weighted statistics
    - `skelhub/evaluation/graph_evaluator.py`
    - `tests/test_evaluation_graphml.py` (local only; `tests/` is git-ignored)
  - Modified:
    - `skelhub/io/graphml_reader.py`: opt-in `allow_empty` and `allow_missing_edge_paths`; a `directed` flag; `edge_paths_stored`; defaults unchanged
    - `skelhub/evaluation/validation.py`: `prepare_spatial_frame` extracted from `prepare_skeleton_volume`, with no behaviour change
    - `skelhub/evaluation/geometry.py`: `f1_score` extracted, with no behaviour change
    - `skelhub/evaluation/reporting.py`, `skelhub/evaluation/__init__.py`
    - `skelhub/core/models.py`, `skelhub/core/__init__.py`: new fields and dataclasses, schema 3.0
    - `skelhub/api.py`, `skelhub/cli/main.py`, `skelhub/gui/evaluate_tab.py`
    - `tests/test_gui_evaluate.py`, `tests/test_evaluation_interfaces.py`, `tests/test_evaluation_foreground_edt.py`: schema 3.0, file filter, GraphML GUI tests
  - Docs: `docs/evaluation.md` (new "GraphML inputs and sampling" section; graph formulas beside the voxel ones; topology, endpoints, empty inputs, report and limitations), `docs/API.md`, `docs/StructuredOutput.md`, `docs/GUI.md`, `docs/architecture.md`, `docs/algorithms.md` (Laplacian exports), `docs/postprocessing.md`, `README.md`. `docs/visualization.md` needed no change.
- **Architecture decisions**:
  - GraphML has its own input → metrics → orchestration modules, mirroring the voxel ones. These are shared rather than copied: affine/unit validation (`prepare_spatial_frame`), tolerance normalization, the matching slack, F1, the status names and reporting.
  - Dispatch sits in the evaluation layer; `api.evaluate_prediction_path` stays a thin pass-through used by both the CLI and the GUI.
  - The reader relaxations are opt-in, so the viewer, EDT Heat and Check keep their stricter contract.
  - Results keep one `EvaluationResult` type. Graph-specific data lives in new fields (`graph`, `*_length_um`); voxel fields never hold lengths.
- **Assumptions** (confirmed with the user on 2026-11-06):
  - A file that declares no `centerline_voxel_points` key (Laplacian `--graph_output`) is evaluated as straight node segments, with a warning. A key missing on some edges is rejected.
  - Stored world coordinates (X/Y/Z, `centerline_world_points`) must match the coordinate image's stored affine applied to `voxel_pos`, within $10^{-3}$ × the smallest stored spacing; otherwise the file is rejected.
  - Points outside the image extent (index below $-0.5$ or above $n - 0.5$) warn and do not stop evaluation.
  - Sheared coordinate images are rejected, as for NIfTI.
  - My own choices:
    - endpoint tolerance $10^{-6}$ voxel per axis
    - "repeated point" means exact equality
    - a missing GraphML `edgedefault` counts as directed (the GraphML schema default)
    - the coordinate image must be 3D
    - P95 uses a $10^{-12}$ relative slack on cumulative weights
    - the distance-index piece length is the smallest spacing (this does not affect results)
- **Limitations**:
  - Means, P95 and coverage are midpoint-rule approximations without a reported error bound; only the maxima are bounded.
  - Geometry ignores radii and node volumes. Crossing edges without a shared node stay disconnected.
  - NIfTI and GraphML scores are not interchangeable (voxel vs length weighting, different P95 definitions).
  - Laplacian `--graph_original` can store a zero-length edge as one point; such files are rejected, per the zero-length rule.
  - No branch matching or NetMets; no mixed GraphML/NIfTI comparison; GraphML is file-only (no in-memory graph entry point).
- **Performance** (synthetic 2,000-edge tree, ≈ 398 mm of curves, 5 µm spacing, pred = jittered ref):
  - automatic $h$ = 0.5 µm, 1.92 × 10⁶ samples: 9.9 s, peak RSS 235 MB (108 MB baseline)
  - $h$ = 2.5 µm: 3.4 s
  - 200 edges: 0.85 s
  - Memory: about 16 B per midpoint, plus fixed 65,536-point chunks.
- **Tests**:
  - New `tests/test_evaluation_graphml.py` (68):
    - identical geometry under resampling and degree-2 subdivision; analytic offsets, weighted coverage and percentiles; length (not point) weighting
    - missing and extra branches; reversed paths; broken loops, self-loops, parallel edges, components and isolated nodes
    - empty graphs (no nodes vs no edges); zero-length and repeated points; inconsistent, missing and malformed paths; directed graphs (default, missing, per edge)
    - straight-segment files; world-coordinate mismatch; out-of-image warnings; anisotropic and rotated affines; unknown, declared and conflicting units; voxel tolerances
    - non-mask coordinate images; automatic and custom steps, invalid steps
    - k-d distances against brute force; segment vs vertex distances; the Hausdorff bound at 5 steps and convergence
    - graphgen, cleaner and Laplacian outputs; API/CLI/JSON agreement; CLI errors; NIfTI field meanings
  - `tests/test_gui_evaluate.py` +8: input switching and mixed pairs, coordinate unit and sampling readiness, worker-thread API capture, result labels and lengths, freshness, rejection handling, export, layout at 1366×768 and 850×560.
  - Updated for intended changes: schema `3.0` (3 assertions) and the skeleton file filter.
  - Full suite: 504 passed (428 before). Layout also checked with offscreen screenshots at 1366×768 and 850×560.
- **Remaining risks / next steps**:
  - Runtime grows with length / $h$; very large graphs at the automatic step may take minutes. The custom step is the lever.
  - Consider reporting an error estimate for the means and coverage; consider an in-memory graph API, branch matching and NetMets.
- **Suggested commit message**: `Add evaluation v3: continuous GraphML evaluation in CLI, API and GUI (schema 3.0)`

## 2026-10-03 16:16 AEST — Optional foreground EDT-sum agreement; cm/nm unit declarations (schema 2.1)

- **What changed**:
  - New optional metric, **Foreground EDT-sum Agreement**: one full-volume EDT of a shared binary foreground mask (µm), sampled at every prediction and reference skeleton voxel. Per skeleton: EDT sum, mean EDT, voxel count, outside-mask count and fraction. Comparison: signed and absolute relative difference of the sums, as fractions of the reference sum.
  - Inputs: `--foreground` / `--foreground-spatial-unit` (CLI); `foreground_path` / `foreground_spatial_unit` (`evaluate_prediction_path`, `evaluate_skeleton_files`); `foreground_mask` (`evaluate_skeleton_volumes`); `foreground` / `foreground_spatial_unit` (`evaluate_skeleton_result`). A unit without a mask is rejected.
  - Units: declarations are now `cm`, `mm`, `um`, `nm` (CLI choices and GUI selections for all three inputs; GUI shows µm). Headers still read as metre, mm and micron (→ `um`). Python keeps the legacy `meter` / `micron` spellings; the CLI no longer offers them.
  - Reports: terminal section after geometry displacement (also non-verbose), percentages for relative differences and outside fractions; JSON `foreground_edt_agreement` (null without a mask) with its own definition id `skelhub-foreground-edt-sum-v1`, boundary policy and mask provenance; per-field `unavailable` reasons. `schema_version` 2.0 → 2.1; 2.0 fields and `skelhub-voxel-v2` unchanged.
  - GUI Evaluate tab: optional **Shared foreground mask** row with Clear, unit selector and header details; new results section; mask path, file identity and declared unit are part of `EvaluationRequest`, so adding, changing, clearing, editing on disk or re-declaring the mask marks results outdated. Each input's header details now sit on its spatial-unit line, which keeps **Evaluate** visible at 1366×768 with three inputs.
- **Files**:
  - Added: `skelhub/evaluation/foreground_edt.py`.
  - Modified: `skelhub/core/models.py`, `skelhub/core/__init__.py` (`ForegroundEdtSummary`, `ForegroundMaskInfo`, `ForegroundEdtAgreement`, `EvaluationResult.foreground_edt`, schema 2.1); `skelhub/evaluation/validation.py` (unit tables, `prepare_foreground_mask`, `validate_foreground_grid`); `skelhub/evaluation/evaluator.py`; `skelhub/evaluation/reporting.py`; `skelhub/api.py`; `skelhub/cli/main.py`; `skelhub/gui/evaluate_tab.py`; `skelhub/gui/services.py` (non-3D preview message no longer says "Skeleton").
  - Docs: `docs/evaluation.md`, `docs/GUI.md`, `docs/StructuredOutput.md`, `docs/API.md`, `docs/architecture.md`, `README.md`.
- **Decisions and assumptions**:
  - The mask goes through the skeleton validation (binary, 3D, affine, orthogonality, header spacing, units), then all-zero and all-one masks are rejected; an invalid mask rejects the run.
  - EDT uses the reference spacing in µm (all grids are already validated equal). No padding, no crop; foreground on any image face adds a warning.
  - Outside-mask skeleton voxels sample 0 and stay in sums and denominators, with a warning per skeleton.
  - Reference sum 0 gives null relative differences with a reason that says whether the reference is empty or lies outside the mask.
  - `metadata.source_spatial_units` still records the raw header label (`micron`); the effective unit is `um`. Mask provenance lives in the new JSON block, so existing `metadata` and `config` are unchanged for every run.
  - Foreground warnings appear in `EvaluationResult.warnings` and again in `foreground_edt.warnings` (shown in the GUI section).
  - A known header unit that is not a choice (metres) is shown as the locked dropdown's placeholder rather than added as an item.
- **Tests**:
  - New `tests/test_evaluation_foreground_edt.py` (42): analytic anisotropic box distances; identical, fewer-voxel, off-centre and equal-sum-but-different skeletons; outside-mask samples; empty and zero-sum cases; boundary-touching mask without padding; skeleton-crop counterexample; no-mask parity with masked runs; invalid masks and grid mismatches; cm/mm/um/nm grids with translation (files and arrays); mixed declarations; metre/mm/micron headers; unknown and conflicting mask units; legacy spellings; array/file/`SkeletonResult`/CLI parity; JSON schema, null reasons and provenance; terminal order and percentages.
  - `tests/test_gui_evaluate.py` +13 (unit choices, optional mask, API capture on the worker thread, results rendering, unavailable values, stale results, invalid and mismatched masks, canonical export); layout check covers the mask rows.
  - Updated for intended changes: schema `2.1`, CLI unit choices, `unavailable` gains `foreground_edt_agreement` for no-mask runs.
  - Full suite: 428 passed. Layout checked with offscreen screenshots at 1366×768 and 850×560.
- **Limitations and risks**:
  - The full-volume EDT costs about 50 bytes per voxel at peak (measured ≈ 0.63 GB extra for 300×300×150; ≈ 1.1 s). It cannot be cropped.
  - Masks touching the image boundary can overestimate clearance there; this is warned, not corrected.
  - The sum depends on sampling, orientation and resolution, and is not a branch-length integral. Equal sums do not show spatial or topological agreement.
  - CLI change: `--*-spatial-unit micron` must become `um`. Files whose unknown-unit values are in metres can no longer be declared on the CLI (no `m` choice); Python's legacy `meter` still works.

## 2026-10-01 23:07 AEST — Add an Evaluate tab to `skelhub gui`

- **What changed**:
  - New **Evaluate** tab (sixth tab) running the existing evaluation through `skelhub.api.evaluate_prediction_path` on the window's background worker.
  - Inputs: prediction and reference NIfTI rows (NIfTI-only Browse filter). Header preview shows shape, header unit, effective unit and spacing in µm, read after a 400 ms pause in typing or when editing finishes.
  - Spatial units, per file:
    - known header units are filled in and locked, and never sent as overrides
    - unknown units start at "Select spatial unit…" and block Evaluate until chosen; only these are passed as `pred_spatial_unit` / `ref_spatial_unit`
    - unsupported codes and non-3D files are errors
  - Tolerances: comma- and/or space-separated values, order kept, first value primary. Unit is µm (default) or voxels. Voxel tolerances on anisotropic grids are explained and blocked.
  - Results:
    - status, primary tolerance and primary F1 cards
    - coverage, supporting counts, distance (µm), topology (with Betti-count agreement) and endpoint tables
    - warnings, and N/A values with their reasons as tooltips
  - Freshness: any input or setting change, a file changed on disk (checked before evaluating and exporting), or a failed rerun marks results outdated and disables export.
  - **Export JSON…** uses `write_evaluation_json`, with a JSON save dialog and the window's existing overwrite confirmation.
- **Files**:
  - Added: `skelhub/gui/evaluate_tab.py`.
  - Modified:
    - `skelhub/gui/app.py`: tab registration, `job_finished` hook, tab `min-width` 104 → 96 px so six tabs fit the 850 px minimum width without scroll arrows.
    - `skelhub/gui/services.py`: `inspect_nifti_header`, `file_identity`, `NiftiHeaderPreview`.
    - `skelhub/evaluation/validation.py`: see the backend fix below.
  - Docs: `docs/GUI.md` (Evaluate section, six tabs), `docs/postprocessing.md` (tab → service line). `docs/evaluation.md` is unchanged.
- **Backend fix** (no contract change):
  - nibabel's `get_xyzt_units` raised `KeyError` for undefined unit codes (spatial 4–7, or an undefined time code), so the CLI showed a traceback.
  - New `header_spatial_unit` reads only the spatial bits. Undefined spatial codes are now rejected through `resolve_spatial_unit` as "unsupported spatial unit 'unrecognized code N'", which is what `docs/evaluation.md` already describes. A valid spatial code with an undefined time code now works.
- **Architecture**:
  - The tab is built like EDT Heat: the window passes in the row widget, launcher, log, error dialog and overwrite confirmation, so there is no import of `app.py`.
  - The tab computes no metrics. Unit and tolerance checks call the evaluation's `resolve_spatial_unit` and `normalize_tolerances`; the GUI only splits tolerance text into numbers.
  - Results are rendered on the GUI thread from the returned `EvaluationResult`. A run is described by a frozen `EvaluationRequest` (paths, file identity, declared units, tolerances, unit); a result is current only while that request still matches the controls and the files on disk.
- **Assumptions and decisions**:
  - Header previews are read on the GUI thread. They are small header reads, debounced, and guarded against stale paths.
  - Evaluate stays enabled on a preview shape mismatch, with an inline note, so the evaluation itself rejects it and its error is shown.
  - A file changed on disk is re-read before running or exporting, which resets a declared unit for that file.
  - Backend warnings are shown word for word; a note explains that `--pred-spatial-unit` / `--ref-spatial-unit` in them are the GUI's unit selections.
  - JSON export writes synchronously; it is small.
- **Tests**:
  - New `tests/test_gui_evaluate.py` (40): registration and layout at 1366×768, 1280×720 and the minimum size, with no tab-bar scrolling for any current tab; locked known units; unknown-unit flow and independence; spacing previews; reset on path change; stale previews; unsupported codes; tolerance parsing; anisotropic voxel tolerances; API arguments on a worker thread; shape and affine rejection; unchanged files; table values; empty statuses and N/A; outdated marking; disk changes; failed reruns; canonical export; cancel and overwrite.
  - `tests/test_evaluation_spatial_units.py` +1 (undefined unit codes).
  - Tab-list assertions updated in `tests/test_gui_smoke.py` and `tests/test_gui_edt_heat.py`.
  - All GUI and evaluation tests: 161 passed. The layout was also checked visually with offscreen screenshots at 1366×768 and 850×560.
- **Limitations**:
  - Evaluation cannot be cancelled. The worker thread has no safe stop, so no cancel button was added.
  - Changes on disk are detected only when evaluating, exporting, or after an input or setting change, not continuously.
  - Header reads on a very slow network filesystem could briefly block the window.
  - Large volumes need the same memory as `skelhub evaluate` (about 0.65 GB for 300×300×150).

## 2026-10-01 22:28 AEST — Allow declared spatial units for NIfTI headers with unknown units

- **What changed**:
  - New `skelhub evaluate` options `--pred-spatial-unit` / `--ref-spatial-unit` (`meter`, `mm`, `um`, `micron` as an alias of `um`; no default).
  - Matching keywords `pred_spatial_unit` / `ref_spatial_unit` on `skelhub.api.evaluate_prediction_path`, `evaluate_skeleton_files` and `evaluate_skeleton_result` (applied to `input_volume` / `reference`).
  - Rules: a known header unit is used; an equivalent declaration is accepted with the header as source; a conflicting declaration is rejected; an `unknown` header uses the declaration and adds a warning, or is rejected with flag instructions; unsupported header or declared units are rejected.
  - A declaration labels the stored numbers and never rescales them. One factor converts header spacing, the affine linear part and the translation, but not the homogeneous row.
  - Prediction and reference shapes are now compared before units are resolved, so a shape mismatch is reported first.
  - Provenance: one warning per declared input, giving the input, the unknown header unit, the effective unit and the resulting spacing in µm. It appears in the normal terminal report, `EvaluationResult.warnings` and the JSON. `metadata` keeps `source_spatial_units` (the header value, `null` for arrays) and adds `effective_spatial_units` and `spatial_unit_sources` (`header`/`user`). The verbose terminal report also prints the units.
- **Files**:
  - `skelhub/evaluation/validation.py`: `resolve_spatial_unit`, `ResolvedSpatialUnit`, `unit_factor_to_um`, `read_skeleton_nifti` / `prepare_skeleton_nifti`, `require_matching_shapes`. `SkeletonVolumeInput.units` replaces the stored `spatial_unit`, which is now a property. `_unit_factor` was removed.
  - `skelhub/evaluation/evaluator.py`, `skelhub/evaluation/reporting.py`, `skelhub/api.py`, `skelhub/cli/main.py`.
  - Docs: `docs/evaluation.md` (new "Unknown header units" section and related lines), `docs/API.md`.
- **Assumptions**:
  - Effective units use canonical names (`micron` becomes `um`). `source_spatial_units` keeps the raw header string.
  - For in-memory arrays, `spacing_unit` is recorded as source `user` with header unit `null`. No warning is given, because no header claimed `unknown`.
  - A `VolumeData` without a NIfTI header counts as `unknown`, so it can be evaluated with a declaration. Previously it was always rejected.
- **Tests**:
  - New `tests/test_evaluation_spatial_units.py` (27 cases): resolution table, aliases, conflicts, invalid values, mm/µm grid equivalence, translation conversion, no inheritance between inputs, 1 µm labelling, shape-first errors, shear/header/binary checks still enforced, unchanged files and in-memory metadata, CLI/API/`SkeletonResult` integration, warnings in terminal and JSON, unchanged known-unit results.
  - Two expected error-message assertions updated in `tests/test_evaluation_interfaces.py`.
  - Evaluation tests: 84 passed.
  - Manual check: the lsys `Lnet_i12_4` pair now evaluates with `--pred-spatial-unit um --ref-spatial-unit um` and gives the same numbers as the earlier header-patched run; the input file checksum is unchanged.
- **Limitations**:
  - The user must know the stored unit; a wrong declaration (for example `mm` for µm values) gives distances off by 1000×. The warning shows the effective spacing so this can be spotted.
  - `scripts/run_eval.sh` has no dedicated flags; pass the new options after `--`.

## 2026-10-01 16:36 AEST — Replace v1 evaluation with coverage, displacement, topology and endpoint metrics

- **What changed** (`skelhub evaluate`, Python API, report schema `2.0`):
  - Geometry coverage: directional precision $|\{p : d(p,S_r) \le \tau\}| / |S_p|$, recall $|\{r : d(r,S_p) \le \tau\}| / |S_r|$ and F1, one result per tolerance. Each direction has its own matched/unmatched voxel counts.
  - Displacement (µm): directional means, symmetric mean, symmetric P95 = max of the directional P95s (NumPy `linear`), and Hausdorff distance. Distances come from an exact physical EDT on the bounding box of both skeletons.
  - Topology: $\beta_0$ (26-conn components), $\beta_2$ (6-conn enclosed background), $\chi$ (scikit-image, connectivity 3), $\beta_1 = \beta_0 + \beta_2 - \chi$, on the original skeletons after cropping and padding. Reports counts, signed and absolute differences, and "Betti-count agreement".
  - Endpoint diagnostics: 26-neighbour degree-1 voxel counts and their difference.
  - Empty-input statuses: `ok`, `empty_prediction` (zero coverage, null distances), `empty_reference` and `both_empty` (null geometry, with reasons). Strict JSON with no NaN.
  - Validation: binary 3D inputs; known units only (`unknown` rejected, per user decision); full affine comparison in µm (tolerance $10^{-3}$ × smallest spacing); equivalent units accepted; sheared grids rejected; NIfTI pixdim must match the affine.
  - Tolerances: `-b/--buffer-radius` takes one or more values (first is primary, no default). `--buffer-radius-unit` keeps its `voxels` default, per user decision; voxel radii are converted to µm on isotropic grids and rejected on anisotropic ones. Duplicate, negative and nonfinite values are rejected.
- **Files**:
  - Modified: `skelhub/core/models.py` (new `ToleranceMatch`, `DistanceSummary`, `GeometryResult`, `BettiNumbers`, `CountComparison`, `TopologyResult`, rewritten `EvaluationResult`), `skelhub/core/__init__.py`, `skelhub/evaluation/{validation,geometry,evaluator,reporting,__init__}.py`, `skelhub/api.py`, `skelhub/cli/main.py`.
  - Added: `skelhub/evaluation/topology.py`, `skelhub/evaluation/endpoints.py`.
  - Removed: `skelhub/evaluation/morphology.py` (v1 OCC/BCC/E normalization; endpoint counting moved to `endpoints.py`).
  - Docs: `docs/evaluation.md` (v2 first; v1 kept below as "Legacy v1 evaluation — historical reference", tag `v0.6.0`), `docs/API.md`, `docs/StructuredOutput.md`, `docs/architecture.md`, `README.md`.
- **Intentional compatibility breaks**:
  - `TP`, `FP`, `FN`, `Cp`, `Cr`, `OCC`, `BCC`, `E`, the clipped/normalized variants, `P`, `buffer_radius*` and `input_path` were removed from `EvaluationResult`. JSON `raw_metrics`/`normalized_metrics` were replaced. No legacy mode; use tag `v0.6.0` for v1.
  - `evaluate_skeleton_volumes` now requires `spacing_unit`. An optional shared `affine` was added.
  - Previously accepted inputs are now rejected: unknown units, affine mismatches (for example a 100-unit origin shift), sheared grids, and voxel tolerances on anisotropic grids.
- **New API**: `evaluate_skeleton_result(prediction, reference, *, input_volume, buffer_radius, ...)` in `skelhub.evaluation` and `skelhub.api`. `input_volume` supplies the prediction's affine and units.
- **Assumptions and tradeoffs**:
  - A relative slack of $10^{-5}$ applies to $d \le \tau$, isotropy and pixdim checks. This absorbs float32 header rounding; without it a 50 µm tolerance misses axial neighbours at 0.05 mm spacing.
  - A voxel-unit tolerance is multiplied by the mean spacing; this only applies on isotropic grids.
  - With `empty_reference`, all coverage counts are null, not just the scores.
  - EDT rather than a k-d tree, as the plan suggested: identical exact distances, but $O(N)$ memory over the shared bounding box (about 0.65 GB peak, 4 s, for a 300×300×150 pair).
- **Tests** (local only; `tests/` is gitignored):
  - `tests/test_evaluation_metrics.py`: 23 analytic geometry, topology and endpoint cases.
  - `tests/test_evaluation_interfaces.py`: 34 validation, empty-input, JSON, CLI and entrypoint-agreement cases.
  - Full suite: 304 passed.
  - Manual CLI run on a header-patched lsys MCP/ground-truth pair.
- **Limitations and risks**:
  - The lsys data in `test_data/` (and therefore `scripts/run_eval.sh` on it) has `unknown` units and is now rejected until its headers declare units.
  - The `Lnet_i12_4` lsys reference reports $\beta_1 = 118$; this looks like crossing or touching branches in the rasterized ground truth. Not investigated.
  - Deferred: GraphML input, dataset aggregation/Macro-F1, endpoint/junction matching, branch recovery, path connectivity, branch length/tortuosity.

## 2026-10-01 15:01 AEST — Document evaluation limitations and counterexamples

- Updated `docs/evaluation.md` with consolidated limitations covering mixed-count completeness, tolerance-only geometry, missing 3D cycle counts, count-only structure comparisons, forgiving score normalization, incomplete spatial validation, and the framework/input scope.
- Added reproducible counterexamples for duplicate-voxel completeness inflation, a missing half-line, an empty prediction, a broken loop, and accepted affine mismatch. Corrected the documented morphology sign to match current code, including zero-reference handling.
- Clarified physical-radius semantics and proposed 50 µm as the initial tolerance for 50 µm fixtures, with 100 µm only as an optional sensitivity result. Recorded the user's decision to defer GraphML support.
- Described a future voxel-only cycle metric using foreground components, enclosed background cavities and Euler characteristic. Recommendations are explicitly unimplemented; no runtime behaviour, dependencies or CLI defaults changed.
- Validation: reproduced all tabulated metric values and the accepted 100-unit affine translation; checked the proposed voxel Betti calculation on a line, closed loop, broken loop and hollow shell; executed the documentation example; `git diff --check` passed.
- Limitations: these are diagnostic examples rather than a full metric validation suite. Cycles depend on the declared digital connectivity and equal cycle counts do not establish structural correspondence. Broader algorithm tests were not needed for this documentation-only update.

## 2026-09-30 23:04 AEST — Fix EDT Heat GraphML thread safety, help tooltips, and dropdown colours

- **GraphML warning in the terminal** (laplskel `0001.graphml`, which stores a node data attribute `id`):
  - Cause: python-igraph installs its warning and error handlers only on the thread that imported igraph. On the GUI's worker thread, igraph's C reader printed "Could not add vertex ids…" straight to stderr, bypassing the existing Python warning filter. The graph itself loaded correctly.
  - Found while checking: on the same worker threads, a malformed GraphML (truncated file, edge to an unknown node) **aborted the whole process** instead of raising an error.
  - Fix: `skelhub/io/graphml_reader.py` `read_graph_voxel_geometry` now streams GraphML with `xml.etree.ElementTree` instead of igraph. It keeps igraph's conventions: file order, key `<default>` values, missing values as None, and a node data attribute `id` replacing `<node id>` (so node IDs still match `graph_node_ids` and graphviz). Malformed files raise `ValueError` ("Failed to load GraphML file …").
  - The igraph-based `read_graphml` is unchanged for its callers. python-igraph exposes no way to install its handlers on another thread; its C core hides the setters.
  - Verified: node IDs, edge order, and `voxel_pos` match igraph on all 4,941 GraphML files under 30 MB in SkelHub `test_data` and `Laplacian_Flow_Skeletonisation/tests/test_output`. The reported pair now calculates quietly for both Distance and Local EDT ratio (184 nodes).
- **? tooltips sometimes not appearing**:
  - Cause: Qt's delayed hover tooltip is skipped while the window is inactive and restarts when the pointer moves over the 16 px icon.
  - Fix: new `HelpIcon` in `skelhub/gui/edt_tab.py` shows its text immediately on enter or click and hides it on leave. The hover target is 22 px.
- **Dropdown hover text turning white**:
  - Cause: the stylesheet styled the combo box but not its popup. Fusion's menu-style delegate drew the hovered item as white text on white.
  - Fix: `skelhub/gui/app.py` styles the popup (dark text; hovered item #0f4d52 on #d8ecec, 7.8:1 contrast; disabled combos greyed) and gives every combo box a `QStyledItemDelegate` so the item rules apply. This covers all tabs.
- Docs: `docs/GUI.md` (hover or click help; GraphML `id` attribute), `docs/architecture.md` (why geometry parsing avoids igraph).
- Tests:
  - `tests/test_edt_heat_processing.py`: +6. A GraphML with an `id` attribute and an edge default is calculated on a worker thread with no terminal output, and its node IDs match igraph. Five malformed files raise `ValueError` on a worker thread; with the old reader this test run crashed with a core dump.
  - `tests/test_gui_edt_heat.py`: +2. Help icons show on enter while the window is inactive and hide on leave. Every combo uses a styled delegate, and the hovered Colour by item is highlighted with at least 4.5:1 text contrast.
  - Full suite: 247 passed; compilation passed. The layout is unchanged (the 1366×768 page still does not scroll).
- Limitations and risks:
  - The Check, Crop patches, and Clean tabs still call igraph's GraphML reader on worker threads. They can print the same warnings and abort on malformed GraphML. Not changed here.
  - Tooltip and popup behaviour was checked offscreen with synthetic events and grabs, not on a live X11 display.
  - The stdlib reader holds each node's and edge's attributes briefly while streaming. Very large GraphML (over 100 MB) is slower than igraph.

## 2026-09-30 17:38 AEST — Add Local EDT ratio to EDT Heat

- Added a **Local EDT ratio** option under a new **Colour by** selector (Distance / Local EDT ratio) in the EDT Heat tab. It is a first centeredness indicator: $r(p) = D(p) / \max(\{D(p)\} \cup \{D(q) : q \in Q(p)\})$, where $Q(p)$ holds the foreground voxel centres within $\alpha D(p)$ (physical) in the same 26-connected foreground component.
  - Works for NIfTI skeleton voxels and GraphML nodes (ball centred at the fractional `voxel_pos`, trilinear $D(p)$).
  - **Radius multiplier α** spin box: 1.0–3.0, default 1.5, step 0.1, enabled only for the ratio, with a **?** hover tooltip.
  - Distance views, including Surface distance, are unchanged. Algorithm backends and `skelhub graphviz` are untouched.
- New file: `skelhub/evaluation/centeredness.py`. It holds the kernel (`local_edt_ratio`), α validation, 26-connected labelling, component assignment for voxels and fractional points, and a `SkeletonResult` + `VolumeData` adapter (`local_edt_ratio_for_skeleton`). Pure NumPy/SciPy.
- Modified files:
  - `skelhub/postprocessing/edt.py`: `compute_edt_heat(..., metric=, alpha=)`. It reuses the one EDT crop, labels that crop once, and stores `edt_values`, `local_max_values`, `search_radii`, `component_ids`, `neighbour_counts`, `extends_beyond_image`, `alpha`, `connectivity`. New `EdtHeatResult` helpers: `is_ratio`, `settings_label`, `value_unit_label`, `value_title`, `value_range`, `sample_warnings`.
  - `skelhub/visualization/heatmap.py`: optional fixed `value_range` for bands and gradient (0–1 for the ratio). The data-range output is unchanged.
  - `skelhub/visualization/edt_heat.py`: legend title and range from the result; `HeatPick` shows ratio inputs (EDT, local max, α, radius) and sample warnings.
  - `skelhub/gui/edt_tab.py`: settings row (Colour by, Distance method, α with help icons) above the Calculate/status row. Also: config-aware amber "not yet applied" status, cache keys with metric/method/α/connectivity, and in-flight results for changed settings cached but not shown. The method selector locks to Voxel EDT in ratio mode and restores the last choice afterwards.
  - `skelhub/gui/app.py`: the new selectors are disabled during jobs.
  - Docs: `docs/GUI.md`, `docs/evaluation.md`, `docs/postprocessing.md`, `docs/architecture.md`, `docs/visualization.md`, `README.md`.
- Architecture:
  - The numerics live in `evaluation/`, independent of Qt, VTK, and files. `postprocessing/edt.py` imports the kernel; the adapter imports the EDT helpers lazily, so there is no import cycle.
  - The kernel is not exported from `skelhub.evaluation.__init__`, so importing evaluation does not start loading postprocessing.
  - The GUI no longer bumps its generation on setting changes. It checks the result's settings against the current ones instead, so switching settings and back does not waste a finished job.
- Assumptions and decisions:
  - "Limited neighbourhood support" means no same-component voxel centre in the ball other than one at $p$ itself (within $10^{-9}$ × the smallest spacing). The ratio stays 1 and the sample is flagged.
  - Ball-boundary tolerance is $10^{-6}$ relative. $10^{-9}$ was tried first; float32 NIfTI affines pushed exact on-sphere voxels ~3×10⁻⁸ outside, so the result depended on header rounding.
  - The image-border warning is geometric: it fires whenever a ball crosses $[0, n-1]$ on any axis, even where the foreground does not reach that border, following the plan's wording.
  - `alpha` passed with `metric="distance"` is an error rather than silently ignored.
  - Conflicting component assignments cannot occur with 26-connectivity (cells sharing a point are 26-adjacent), but the check is kept for safety.
- Tradeoffs:
  - The second control row costs height. Page spacing went 8→6 px and top/bottom margins 12→10 px. At 1366×768 the page still does not scroll; the viewer is 302 px tall instead of 324. At 1280×720 the page scroll grows from 24 to 46 px, and at 850×560 from 184 to 206 px.
  - The tab description was shortened so it does not set a minimum page width at 850 px.
- Tests:
  - New `tests/test_centeredness.py` (38 tests):
    - brute-force agreement (whole-volume search) for voxel and fractional samples, isotropic and anisotropic
    - centred and displaced samples with exact values
    - lower bound held and reached; wall plateau at $1/(1+\alpha)$
    - ratio non-increasing in α
    - α accepted at 1.0, 1.5, 3.0; rejected below, above, NaN, ±inf, non-numbers
    - non-positive or non-finite D(p) rejected
    - disconnected neighbour excluded, bridged neighbour included
    - face, edge, and corner contact
    - point component assignment on cell boundaries, missing and conflicting
    - sphere-boundary tolerance
    - image border versus internal crop; limited support
    - `SkeletonResult` adapter; rotated anisotropic affine through files; GraphML fractional nodes
    - unsupported settings
  - `tests/test_edt_heat_visualization.py`: +3 (fixed range, constant values, legend title without unit, pick details and warnings).
  - `tests/test_gui_edt_heat.py`: +6 (defaults, range clamping, hover help, method locking and restore, outdated status, per-α cache, distance cache independent of α, camera and selection kept, NIfTI bands on 0–1, stale ratio result cached not shown, settings rows without overlap at 1366×768, 1280×720, 850×560). Two existing tests now build `_pending` with the settings tuple.
  - Full suite: 239 passed (192 before); no destructor warnings; compilation passed.
- Performance (exact search, NumPy, no `tracemalloc`; peak RSS matched the distance run within ~10 MB in every case):
  - L-system i4 (Lee94, 511 voxels): +0.2 s at α 1.0, 1.5, and 3.0.
  - L-system i8 (1,333 voxels): +0.3 s.
  - Ex vivo 480×380×270, 1.45 M foreground voxels, skimage skeleton of 178,687 voxels: distance 5.4 s; ratio 9.2 / 9.4 / 10.0 s at α 1.0 / 1.5 / 3.0. Peak RSS ~2.5 GB, set by loading.
  - Same foreground, 44,672 jittered GraphML nodes: distance 5.4 s; ratio 6.5 / 6.8 s at α 1.5 / 3.0. Observed minimum 0.241 at α 3, just under 0.25, as expected for interpolated samples.
  - Thick synthetic tube (radius 25 voxels, 390 samples, radius up to 75 voxels at α 3): +0.28 s; boxes are clipped to the foreground crop.
  - `tracemalloc` inflated the first ex vivo timing to ~36 s; it is not representative.
  - The supplied ex vivo `skel_vessyn_july_cleaned` NIfTI and GraphML did not pair with the foreground (voxels outside it; missing `centerline_voxel_points`) and were rejected with clear messages.
- Limitations and risks:
  - No display was available: the live tooltip hover, on-screen drawing, mouse interaction, and live resizing were not verified. Offscreen window grabs at 1366×768 and 850×560 were inspected; the 3D view itself is blank offscreen (no OpenGL).
  - The ratio is local. It cannot detect a skeleton centred in the wrong structure, and 1 is not a proof of anatomical correctness.
  - The lower bound is guaranteed only for exact voxel-centre samples, not for interpolated graph nodes.
  - Search runs sample by sample in Python (~25 µs per sample here); much larger skeletons or radii will take proportionally longer.
  - A centeredness measure based on Surface distance is deferred.
  - Tests remain local and ignored; `.gitignore` was not modified.

## 2026-09-30 15:51 AEST — Add Surface distance method to EDT Heat

- Added a **Distance method** selector (Voxel EDT / Surface distance) beside Calculate in the EDT Heat tab, with a **?** tooltip holding the definitions. Surface distance is the shortest physical distance from each GraphML node to the foreground's unsmoothed 0.5 marching-cubes isosurface, to triangle interiors, edges, and vertices.
  - NIfTI skeletons stay on Voxel EDT; the selector is disabled for them.
  - GraphML remembers its last method during the session. Voxel EDT behaviour and values are unchanged, and `skelhub graphviz` is untouched.
- New file: `skelhub/postprocessing/surface_distance.py`. It builds the surface (scikit-image Lewiner marching cubes, full affine, bounding-box crop plus one voxel of observed background), queries a VTK static cell locator, runs the containment checks, and provides `SurfaceCache`.
- Modified files:
  - `skelhub/postprocessing/edt.py`: `compute_edt_heat(..., method=, surface_cache=)`; `EdtHeatResult.distance_method` (default `voxel_edt`) and `metric_label`.
  - `skelhub/visualization/edt_heat.py`: legend and selection labels follow the result's method; `show(reset_camera=False)`.
  - `skelhub/gui/edt_tab.py`: selector, info tooltip, per-method result cache, surface cache, amber "not yet applied" status, and camera and selection kept when the same file pair is recalculated.
  - `skelhub/gui/app.py`: the selector is disabled during jobs.
  - Docs: `docs/GUI.md`, `docs/postprocessing.md`, `docs/architecture.md`, `README.md`.
- Architecture:
  - Surface work lives in its own postprocessing module. VTK is used there only for geometry queries; there is no Qt and no algorithm backend.
  - The GUI passes the method and a `SurfaceCache` into the existing background job; rendering stays on the GUI thread.
  - Result cache keys hold both file identities, the method, and the surface parameters. A result is discarded if the generation or method changed while it was computing.
  - No surface-distance volume is built.
- Validation policy (Surface distance, on top of all existing checks):
  - Rejected: fewer than 2 voxels on any axis; no triangles; a closure mesh that does not close.
  - Rejected: nodes beyond the voxel-centre hull [0, n−1]. The user chose rejection over closing at the image edge, since the observed surface does not cover that strip.
  - Rejected: nodes inside a foreground voxel cell but outside the surface. The message explains that the two containment rules differ and suggests Voxel EDT.
  - Nodes within 1e-6 × the smallest spacing of the surface count as on it, with distance 0.
  - Nothing is projected onto the surface, and there is no fallback to Voxel EDT.
  - Foreground at the image border: the calculation runs. The distance mesh stays open and a warning is shown. Inside tests use a separate background-padded closed mesh; it matches the open mesh inside the hull, and its caps never enter distances.
- Tests:
  - New `tests/test_surface_distance.py` (10 tests):
    - a planar boundary separating voxel EDT (3.0 / 4.0 voxels) from surface distance (2.5 / 3.5)
    - no cap contribution at open borders
    - a chamfer-triangle interior closest point (0.5/√3)
    - anisotropic, rotated, translated affine with crop offset
    - fractional and on-surface nodes
    - voxel-cell-inside but surface-outside rejection
    - open-surface containment, valid and invalid
    - border-strip rejection
    - degenerate and empty surfaces
    - NIfTI and unknown-method rejection
    - surface-cache reuse and rebuild after a file change
  - `tests/test_gui_edt_heat.py`: +4 tests for selector enablement and the remembered method, the outdated status, legend and selection labels, no recomputation on colour change, camera preservation across a method switch, the per-method cache, surface rejection messages, and discarding stale method results.
  - Two existing assertions were updated for the renamed legend title ("EDT (mm)" → "Voxel EDT (mm)").
  - Full suite: 192 passed; no destructor warnings; compilation passed.
  - Real data: on the L-system foreground with its graphgen GraphML, all 14 nodes passed surface containment. Surface values were 0.37–0.5 below Voxel EDT. The first surface run took 0.53 s; the cached rerun took 0.06 s.
  - The window was inspected offscreen at 1366×768 and 850×560.
- Limitations and risks:
  - No display was available, so the live tooltip hover, on-screen drawing, mouse interaction, and live resizing were not verified.
  - The surface is inferred from the segmentation, not the true anatomy. It follows the staircase marching-cubes shape, and ambiguous diagonal contacts are resolved by Lewiner's rule, so nodes exactly at such contacts may be rejected.
  - Inside tests use VTK ray casting (`vtkSelectEnclosedPoints`) on the closed copy; points extremely close to but outside the tolerance rely on its intersection tolerance.
  - Distance queries loop over nodes in Python, so very large graphs will be slower.
  - Only the most recent foreground surface is cached.
  - Tests remain local and ignored; `.gitignore` was not modified.

## 2026-09-30 14:23 AEST — Move GUI documentation to docs/GUI.md

- Added `docs/GUI.md` for `skelhub gui`. It covers install and launch, window behaviour (jobs, progress, log, replacement prompts), each of the five tabs, and the full EDT Heat section: inputs, controls, checks, limitations. The page states that the GUI is under active development and currently separate from `skelhub graphviz`.
- `docs/postprocessing.md`: removed the GUI details from the Overview. Added a "Graph Tools GUI" section with only the architecture (tab-to-service mapping, background jobs, shared containment rule) and the `skelhub.postprocessing.edt` method; it links to `GUI.md` for checks and usage.
- `docs/visualization.md`: removed the EDT Heat section and added a pointer to `GUI.md`. The graphviz content is unchanged.
- `README.md`: EDT Heat link now points to `GUI.md`, which is also listed in the docs links and repository tree. `docs/architecture.md` links to `GUI.md` and notes the development status.
- Documentation only; no code or tests changed. Assumption: the per-tab descriptions in `GUI.md` were written from the current `skelhub/gui/app.py` behaviour and not re-verified in a live window.

## 2026-09-30 12:56 AEST — Add EDT Heat tab to Graph Tools

- Added a fifth `skelhub gui` tab, **EDT Heat**. It computes the foreground's physical Euclidean distance transform, samples it on a skeleton NIfTI (each occupied voxel) or GraphML (each node `voxel_pos`, trilinear for fractional positions), and shows the result in an embedded `pyvistaqt` viewer with a vertical legend. NIfTI uses discrete colour bands on physical voxel blocks. GraphML uses a continuous gradient on nodes, with neutral grey curved edges from `centerline_voxel_points`. Controls: four colour presets, band count (NIfTI only), node size and edge thickness (GraphML only), Reset/Fit, and click-to-inspect (EDT, voxel and physical position, node ID). The other four tabs and `skelhub graphviz` are unchanged.
- New files:
  - `skelhub/io/graphml_reader.py`
  - `skelhub/postprocessing/edt.py`
  - `skelhub/visualization/heatmap.py`
  - `skelhub/visualization/edt_heat.py`
  - `skelhub/gui/edt_tab.py`
- Modified files:
  - `skelhub/io/nifti_reader.py`: added `read_binary_mask`.
  - `skelhub/io/__init__.py`
  - `skelhub/postprocessing/checker.py`: moved containment into the module-level `points_in_foreground_cells`; report output unchanged.
  - `skelhub/visualization/_graph_viewer_impl.py`: GraphML point/path parsing and node IDs now come from `graphml_reader` under the old private names; added `_voxel_block_geometry`.
  - `skelhub/gui/app.py`: `PathRow` file filters, fifth tab, narrower tab min-width, group-box style, job-finished hook, viewer shutdown on close.
  - `pyproject.toml`: added `pyvistaqt>=0.11` to the `gui` extra.
- Architecture:
  - Loading and validation live in I/O. The EDT and its sampling live in postprocessing, with no Qt, VTK, or algorithm backend. Colours, rendering, and picking live in visualization and work on any PyVista plotter. Widgets and job flow live in the GUI.
  - Calculation uses the window's existing background worker; results are applied on the GUI thread.
  - The viewer is created once, lazily, when the tab is shown. A re-entry guard stops a second viewer being built during creation.
  - NIfTI blocks use one instanced `vtkGlyph3DMapper`, not one mesh per voxel.
  - Colour changes rewrite one colour array in place: no EDT recomputation, and the camera stays put.
  - Picking maps back to the original sample index. For voxels, the click ray is intersected with each voxel box in voxel-index space. For nodes, positions are projected to the screen and the front-most node under the cursor wins.
- Coordinate, unit, and validation policy:
  - Spacing = affine column lengths. Sheared grids and singular affines are rejected; rotated grids are accepted.
  - Distance labels come from the NIfTI header unit. An unknown unit shows "unit unspecified", never mm, and adds a warning to the log.
  - Rejected with a warning: missing or unreadable files; non-3D, non-finite, or non-binary data; empty foreground; all-foreground volume (no background); NIfTI shape mismatch; affine mismatch (corner offset above 0.001 voxel); empty skeleton; skeleton voxels or graph nodes outside the foreground (checker cell rule); missing or invalid `voxel_pos` or `centerline_voxel_points`; edge paths outside the volume; stored X/Y/Z or `centerline_world_points` disagreeing with the foreground affine. Nothing is resampled or registered.
  - Graph geometry is placed with the foreground affine.
- Assumptions (not separately confirmed): skeleton voxels or nodes outside the foreground count as incompatible inputs and are rejected, not coloured 0. GraphML edges without `centerline_voxel_points` are rejected rather than drawn straight. EDT is measured between voxel centres, and the volume border is not treated as background. The node ID shown is the GraphML `<node id>`, as in graphviz.
- Tradeoffs:
  - The EDT runs on the foreground bounding box plus a one-voxel margin. It is exact (tested against the full volume) and uses less memory. Only samples are cached, not the EDT volume.
  - Band count is limited to 2–16, default 6.
  - At the 850×560 minimum window the tab scrolls vertically; at 1366×768 it fits.
- Tests:
  - 30 new local tests in `tests/test_edt_heat_processing.py`, `tests/test_edt_heat_visualization.py`, and `tests/test_gui_edt_heat.py`, covering:
    - EDT against a brute-force search with anisotropic spacing, and crop equivalence
    - voxel and fractional-node sampling, physical placement, unit labels
    - every rejection path listed above
    - band, constant, and gradient mapping
    - in-place recolouring with the camera kept
    - voxel and node picking on an offscreen VTK renderer
    - tab creation, control states, the background job, and GUI-thread delivery
    - cache reuse, invalidation, stale-result discard, click-versus-drag, legend labels, single viewer creation, shutdown
  - `tests/test_gui_smoke.py` now expects five tabs.
  - Full suite: 178 passed. `git diff --check` and compilation passed.
  - Real data: the L-system foreground with the Lee94 skeleton ran in 0.9 s (300×300×150). A graphgen GraphML of it (14 nodes, 13 edges) passed all checks in 0.8 s. The repository's older `Lnet_i4_0_tort_centreline.graphml` lacks `voxel_pos` and is rejected clearly. Offscreen renders and window grabs at 1366×768 and 850×560 were inspected.
- Limitations and risks:
  - No display was available, so embedded-viewer drawing, mouse rotate/pan/zoom, real click picking, and resizing with a live OpenGL context were not verified. Scene rendering and picking were verified on an offscreen EGL plotter, and the widgets on offscreen Qt.
  - Spatial checks cannot prove shared file provenance.
  - Interpolated node values approximate distances between voxel centres.
  - No large-skeleton warning yet.
  - `qtpy` is forced to PySide6 in-process because PyQt6 is also installed in this environment.
  - Tests remain local and ignored; `.gitignore` was not modified.

## 2026-09-22 16:09 AEST — Add checkbox-driven PR versioning

- Added `.github/PULL_REQUEST_TEMPLATE.md` with summary, changes, testing, breaking changes, and exactly one version choice: bugfix / refactoring (+0.0.1), minor (+0.1.0), major (+1.0.0), or no release. Minor/major increments reset lower components; multi-digit versions are supported.
- Replaced the manual version-increase check in `.github/workflows/version-check.yml` with PR-description validation, including description edits, and added standard-library helper `scripts/release_version.py`. PRs keep the target branch's package version; automation applies the increment after release merges.
- Updated `.github/workflows/release.yml` to release only merged, same-repository `dev → main` PRs. It starts from the exact merged revision, atomically pushes a version commit and tag, and creates release notes from the PR. Reruns verify existing tag ancestry and full file trees before completing publication. No-release selections leave versions and tags unchanged.
- Replaced automatic test deletion/cleanup commits with validation rejecting tracked root test instances. Local tests remain ignored; `.gitignore` was not modified. No application modules, package dependencies, or current package version were changed.
- Updated `README.md`, `docs/architecture.md`, and `scripts/README.md`; added `docs/releases.md` with setup, branch synchronization, and recovery guidance. The user selected existing GitHub Actions rather than the reference repository's `auto` tool; release tooling stays outside framework layers.
- Validation: 38 local tests in `tests/test_release_version.py` passed, including temporary local-remote Git integration tests for atomic publication, reruns, concurrent main advancement, conflicting tags, branch/fork gates, invalid choices, version editing, and no-release behavior. Workflow YAML parsing, embedded shell syntax, Python compilation, and `git diff --check` passed. Test instances are not included in tracked changes.
- Assumptions/limitations: stable X.Y.Z releases only; sync main into dev after releases and let a release finish before another main merge. GitHub must permit the workflow token to push version commits/tags; branch protections are not bypassed. Make Check PR version choice required and replace the previous required-check name if configured. Live Actions execution and remote permissions remain unverified; no remote settings, pushes, or releases were performed.

## 2026-09-22 15:22 AEST — Keep TopoStats responsive on complex graphs

- Moved GUI TopoStats execution from a worker thread to an isolated `QProcess` running `skelhub.gui.topology_worker`. The child streams flushed JSON events for progress, early graph counts/degree histogram, final results, and errors. The GUI event loop now drives the indeterminate bar, elapsed timer, and five-second log heartbeat independently of igraph's exact cycle-basis call.
- Added Cancel TopoStats, which kills the child process and leaves export disabled. The other three tools and explicit report export keep their existing background workflows. The analysis remains exact and unweighted; no cycle-basis approximation or silent cutoff was introduced.
- Diagnosed the user's read-only 6 MB GraphML example: 1,621 nodes, 8,607 edges, one component, and 6,987 independent cycles. GraphML loading took about 0.05 seconds, while a direct minimum-cycle-basis probe exceeded eight seconds. In a GUI run, early counts appeared, the bar remained active at five seconds, Cancel stopped the worker, and a separate uncancelled run completed in about ten seconds in this environment.
- Added local worker-protocol, error, and cancellation tests. Limitation: the exact cycle-basis stage has no reliable percent or ETA; elapsed time and a five-second heartbeat indicate continued work. Verification is recorded below after the full focused suite.
- Verification: 55 focused and regression tests passed; the final cancel-log adjustment passed three worker tests. `git diff --check` and Python compilation passed. No changes were made to the example graph.


## 2026-09-22 15:07 AEST — Restore top tabs and improve histogram readability

- Replaced the Graph Tools side rail with four styled top tabs and a compact dark header. The same four tools and progress/log behavior remain available.
- Stacked the TopoStats histograms vertically so each uses the full content width. Moved Run TopoStats and Export Report above the charts so they stay accessible on a 1366×768 display. The log opens during processing and closes after a successful run when it opened automatically; failed runs keep it visible.
- Added shared collision-aware integer tick placement in `skelhub/gui/charting.py` for both in-window charts and exported PNGs. The chart checks rendered x and y label bounds and reduces tick density when needed, including after a window resize.
- Updated the implemented screenshot and design notes in `docs/design/`. Assumption: “vertical graphs” means stacked charts, retaining vertical histogram bars. Limitation: very dense histograms show a representative subset of labeled bins; all bins remain plotted and exported CSV tables retain every count.
- Verification: 52 focused and regression tests passed; the final chart/layout adjustment passed 11 GUI and topology tests. The populated 1366×768 window was inspected, and `git diff --check` passed.


## 2026-09-22 14:54 AEST — Refine Graph Tools navigation and processing feedback

- Replaced the plain tab strip in `skelhub/gui/app.py` with a dedicated four-tool rail, improved metric cards and input styling, and retained the same Clean, Check, Crop patches, and TopoStats workflows. The older PNG in `docs/design/` remains a concept reference; the design notes and a new screenshot show the implemented layout.
- Added a persistent progress panel and a timestamped log that opens when work starts. Cleaner node processing, crop patch writing, and report file preparation provide measured progress. Checks, graphgen conversion, and minimum-cycle-basis computation show stage messages with an indeterminate bar during work whose completion fraction is unavailable. Errors stop the bar and remain visible in the log.
- Added progress callbacks to the reusable checker/crop services, topology analysis and cache, and report export without changing the script entrypoints. Histogram axes now label integer degree and cycle-size bins explicitly.
- Assumption: percentages describe measurable stages, while an animated bar communicates activity for unmeasurable work. Limitation: no ETA is available for graphgen or exact cycle-basis computation. Verification: 51 focused and regression tests passed after the GUI update; 20 checker and GUI tests passed after the final log refinement; a populated 1366×768 offscreen layout was inspected; `git diff --check` passed.


## 2026-09-22 14:36 AEST — Add standalone Graph Tools GUI and TopoStats

- Added `skelhub gui` with four PySide6 tabs: Clean, Check, Crop patches, and TopoStats. The GUI follows `docs/design/` but excludes its early Graph Generation navigation item and has no 3D view. Added optional `skelhub[gui]` dependencies.
- Moved the checker and cropper logic into reusable postprocessing modules while keeping their script entrypoints; the GUI calls those modules directly. Cleaner uses the existing postprocessing API. Results run in one background worker at a time, with stale-result marking and replacement prompts.
- Added topology analysis of undirected GraphML with input nodes, parallel edges, and self-loops preserved. Skeleton NIfTI is converted through graphgen into a content-keyed cache. Reports show `E - V + C` independent cycles and a complete unweighted minimum-cycle-basis vertex histogram. JSON, CSV, and PNG files are created only on Export Report.
- Added local tests for multigraph counts, degree-2 nodes, directed rejection, NIfTI cache reuse and invalidation, export, direct checker/crop services, and offscreen GUI operation. Updated README, architecture, postprocessing, visualization, and design notes.
- Verification: 51 focused and regression tests passed, including checker, crop, cleaner, graphgen-related, topology, and GUI cases; the 1366×768 offscreen layout was inspected; `git diff --check` passed.
- Assumptions: the graph is undirected; the minimum basis is unweighted; crop remains node-triggered as confirmed. Limitations: one dataset at a time, no 3D view or Graph Generation tab, and minimum-cycle-basis computation can be slow on large graphs. Tests are local and ignored by the repository; `.gitignore` was not changed.


## 2026-09-22 14:17 AEST — Align graph crop node containment with checker

- Updated `scripts/crop_escaping_graph_patches.py` to treat every nonzero
  foreground value as occupied and accept a node point when any touching
  occupied closed voxel cell contains it within `1e-9` tolerance.
- Updated `scripts/README.md` and added boundary, corner, tolerance, volume
  extent, and negative-foreground regression cases in the locally ignored
  `tests/test_crop_escaping_graph_patches.py`.
- Preserved 26-connected component labels, component-specific patches, and
  existing GraphML crop behavior. The user confirmed that only the existing
  node check should be aligned; edge centerline fields remain outside this
  crop trigger's scope, though `checker.sh` reports them separately.
- Verification: focused crop and checker tests (`26 passed`) and
  `git diff --check`. Remaining risk: a graph with confined nodes and escaping
  edge samples still produces no crop; extending the trigger needs an explicit
  component-assignment rule for those samples.
- Added separate GUI concept artifacts in `docs/design/`: a focused PNG
  mockup, its generation prompt, and `gui-concept.md`. The concept shows the
  agreed TopoStats workflow; no GUI behavior was implemented.

## 2026-09-21 23:19 AEST — Activate an inactive viewer before middle-button panning

- Added a middle-button press observer that activates the scene viewport under
  the pointer and binds its renderer before native VTK panning begins.
- Applied the observer to all supported interactor registration paths; the
  middle-button event still reaches VTK's pan interaction.
- Added local ignored regression coverage for press, drag, and release in an
  inactive Multi View viewport, and updated the viewer interaction guide.
- Assumption: "wheel-click" means pressing and dragging the mouse's middle
  button. Limitation: automated coverage uses off-screen VTK; desktop input
  behavior should also be checked interactively.
- Verification: focused Multi View and camera-preservation tests (`12 passed`)
  and `git diff --check`.

## 2026-09-16 19:15 AEST — Show the project version in the GraphViz title

- Changed the default desktop title from `SkelHub Graph Viewer` to
  `SkelHub GraphViz (Version: <version>)`.
- Added a shared version resolver that reads `[project].version` directly from
  `pyproject.toml` in source checkouts. Installed distributions fall back to
  metadata generated from the same project version when `pyproject.toml` is
  not present.
- Avoided the stale local distribution metadata (`0.1.0`); the current source
  title correctly displays the authoritative `0.4.1` value.
- Added local ignored regression coverage for version resolution and the full
  default window title.
- Verification: focused GraphViz tests (`12 passed`) and the full suite
  (`87 passed`).

## 2026-09-16 19:00 AEST — Activate viewport before either mouse drag

- Added a high-priority right-button press handler matching the existing left
  press activation behavior in Multi View.
- Explicitly bound VTK's interactor style to the clicked scene renderer before
  native right-drag zoom begins. This prevents an inactive viewport from
  fighting camera synchronization and flickering during a continued drag.
- Left press now uses the same activation and renderer-binding path before
  custom orbit or GraphML node selection.
- Added local ignored regression coverage for both button observers, native
  right-event propagation, active-view selection, and interactor renderer
  ownership.
- Verification: focused interaction and camera tests (`20 passed`).

## 2026-09-16 18:52 AEST — Bind orientation markers per viewport

- Rebound every enabled orientation widget to its owning scene renderer after
  VTK reactivation. Previously, re-enabled widgets all retained one renderer,
  so only one of four populated Multi View markers was visible.
- Preserved independent visibility: populated views show their own marker and
  clearing one view hides only that view's marker.
- Added local ignored regression coverage for four independent renderer
  bindings and mixed populated/empty marker state.
- Verification: focused visualization tests (`42 passed`) and an off-screen
  2-by-2 render displayed all four markers.

## 2026-09-16 18:45 AEST — Prevent empty Multi View texture errors

- Kept orientation markers disabled for empty viewports and enabled them when
  a GraphML or NIfTI file is assigned. This prevents VTK from repeatedly
  rendering uninitialized X/Y/Z caption textures after an empty session enters
  Multi View.
- Added local ignored regression coverage for empty and newly populated view
  marker state without changing `.gitignore`.
- Verification: focused visualization tests (`41 passed`) and repeated
  off-screen empty-session renders emitted no `vtkOpenGLTexture` errors.
- Limitation: the desktop-specific OpenGL path cannot be exercised directly in
  the headless environment.

## 2026-09-16 18:37 AEST — Expand Double View into Multi View

- Renamed the displayed `Double View` layout to `Multi View` while retaining
  the internal `double` mode identifier for compatibility.
- Added empty `View C` and `View D` viewports through a capped `Add Viewer`
  control: two views use 1-by-2, three use 1-by-3, and four use 2-by-2.
- Centralized viewport geometry for renderer placement, headers, orientation
  axes, and mouse targeting; extended per-view files, appearance, selection,
  and optional camera synchronization across all four views.
- Multi View resets to `View A` plus empty `View B` when re-entered; added
  viewers start empty and do not change the active view. Viewer removal remains
  outside the current scope.
- Updated `README.md` and `docs/visualization.md`. Added focused Multi View
  regression coverage in `tests/test_graphviz_multi_view.py` without changing
  dependencies or `.gitignore`.
- Verification: focused visualization tests (`40 passed`) and the full suite
  (`82 passed`). Desktop interaction remains an environment-dependent manual
  check.

## 2026-09-08 11:00 AEST — Temporarily disable VTK keyboard shortcuts

- Preserved SkelHub's custom keyboard behavior: Left/Right selected-node
  navigation and Node-id text editing, commit, cancel, and deletion keys.
- Added a keyboard firewall that runs the custom `KeyPressEvent` handler first,
  then aborts all `KeyPressEvent` and `CharEvent` propagation to VTK's default
  interactor style.
- The additional `CharEvent` suppression fixes the earlier incomplete change:
  VTK dispatches its built-in printable-key shortcuts separately through
  `vtkInteractorStyle.OnChar()`, so aborting only `KeyPressEvent` did not block
  the `3` stereo-rendering shortcut.
- Updated local ignored observer regression coverage in
  `tests/test_graphviz_filename_marquee.py`; `.gitignore` was not changed.

## 2026-09-08 10:00 AEST — Prevent Node-id typing from toggling VTK hotkeys

- Stopped handled Interactive Node-id keystrokes from propagating to VTK's
  default interactor style. In particular, typing the `3` in an ID such as
  `n8023` no longer toggles stereo rendering and causes a magenta, doubled
  scene; entering the same ID again had previously toggled stereo back off.
- Registered `KeyPressEvent` through the existing high-priority cancellable
  observer path, while retaining the compatibility fallback for interactors
  that do not expose native cancellable commands.
- Added local ignored regression coverage for both handled and unhandled key
  events in `tests/test_graphviz_filename_marquee.py`; `.gitignore` was not
  changed.
- Verification: `python -m pytest -q tests/test_graph_camera_preservation.py
  tests/test_graph_visualization_drop.py tests/test_graphviz_edge_geometry.py
  tests/test_graphviz_filename_marquee.py` (`35 passed`).
- Limitation: the current environment did not provide a desktop display for a
  manual interactive-window check.

## 2026-09-07 10:50 AEST — Closed-cell GraphML confinement

- Changed GraphML point confinement in `scripts/checker.sh` to accept a stored
  point when any in-bounds foreground voxel's closed cell contains it, using a
  `1e-9` coordinate tolerance.
- Covered all cells sharing a face, edge, or corner with the point without
  moving, snapping, or clipping coordinates. Node positions and every supported
  edge coordinate field continue through the shared check; world coordinates
  retain inverse-affine conversion.
- Updated `scripts/README.md` and added local ignored regression cases in
  `tests/test_checker.py` for interiors, shared boundaries, alternate touching
  foreground cells, background-only points, and out-of-volume points.
- Architecture decision: kept the behavior in `points_are_confined()` and
  limited candidate enumeration to the at-most-eight closed cells touching each
  point. CLI behavior, connectivity calculations, NIfTI checks, and stored-point
  scope are unchanged.
- Verification: `python -m pytest tests/test_checker.py -q` (`15 passed`) and
  the supplied Laplacian GraphML check (all three available containment reports
  were `Yes`; graph and foreground component counts were both `1`).
- Assumption: the existing finite 3D coordinate validation remains authoritative.
- Limitation: continuous edge segments remain outside the confinement check.

## 2026-09-01 16:48 AEST — GraphML support in `scripts/checker.sh`

- Added `.graphml` support for `--skeleton` while preserving NIfTI behavior.
- Added separate confinement reports for node `voxel_pos` and each available
  edge geometry field: `centerline_voxels`, `centerline_voxel_points`, and
  `centerline_world_points`.
- Defined confinement as stored-point membership in occupied half-open voxel
  cells; continuous edge segments are intentionally not sampled.
- Added inverse-affine conversion for world-coordinate edge points and weak
  graph connected-component reporting.
- Updated `scripts/README.md` and extended `tests/test_checker.py` with GraphML,
  affine, half-cell boundary, stored-point, and component-count coverage.
- Verification: `pytest -q tests/test_checker.py` (`10 passed`), `bash -n scripts/checker.sh`, and `git diff --check`.
- Assumption: supported GraphML nodes use JSON `voxel_pos`; supported edge
  coordinate fields contain JSON lists of finite 3D points.
- Limitation: arbitrary edge-coordinate attributes and continuous geometry
  between stored points are outside this checker's scope.


## 2026-08-18 17:12 AEST

### Preserve graphviz cameras during Double and Overlay file changes

1. Summary of what changed

- Preserved the full active viewport camera when replacing a file in Double
  View or either layer in Overlay View.
- Kept Double View cameras independent when the layout opens; enabling
  `Sync Camera` now immediately copies the active camera to the other populated
  viewport and keeps later navigation synchronized.
- Prevented file replacement and camera synchronization from recalculating the
  restored clipping range.

2. Files added or modified

- Modified `skelhub/visualization/_graph_viewer_impl.py`.
- Added local ignored regression coverage in
  `tests/test_graph_camera_preservation.py`; `.gitignore` was not changed.
- Modified `docs/visualization.md` and `docs/LOG.md`.

3. Architecture decisions made

- Reused the framework `CameraState` as the complete camera snapshot and kept
  the snapshot on each `ViewState` so Double View camera ownership stays local
  to each viewport.
- Passed an explicit saved camera through scene reconstruction instead of
  suppressing scene fitting implicitly.

4. Assumptions

- File changes include Tools-panel assignments, previous/next navigation,
  imports or drops, and clearing an assigned Double View file.
- Overlay View has one shared viewport camera by construction.
- `Sync Camera`, `Reset View`, and `Fit Preview` are intentional camera-changing
  actions.

5. Limitations

- A replacement dataset can remain completely off-screen when its coordinates
  differ from the preserved camera, as required.
- Desktop interaction was not exercised; coverage uses off-screen PyVista/VTK.

6. Tests run

- `python -m py_compile skelhub/visualization/*.py tests/test_graph_camera_preservation.py`
- `python -m pytest tests/test_graph_camera_preservation.py -q` (`3 passed`)
- `python -m pytest -q tests/test_graph_camera_preservation.py tests/test_graph_visualization_drop.py tests/test_graphviz_edge_geometry.py tests/test_graphviz_filename_marquee.py` (`34 passed`)
- `python -m pytest -q` (`68 passed`)

7. Remaining risks or recommended next steps

- Manually verify file assignments and Sync Camera in a desktop-capable viewer
  using differently scaled or translated GraphML and NIfTI inputs.

## 2026-08-06 15:24 AEST

### Include incident node coordinates in graphgen edge paths

1. Summary of what changed

- Made graphgen `centerline_voxels`, `centerline_voxel_points`, and
  `centerline_world_points` source-to-target paths include both incident node
  coordinates.
- Added rounded, 26-connected endpoint segments to the integer path and
  updated `num_centerline_voxels` accordingly.
- Made empty proto-edge paths serialize usable source-to-target geometry.

2. Files added or modified

- Modified `skelhub/postprocessing/graphgen/graphml.py`.
- Extended local ignored regression coverage in
  `tests/test_graphgen_centerline_coordinates.py`; `.gitignore` was not
  changed.
- Modified `docs/postprocessing.md`, `docs/StructuredOutput.md`, and
  `docs/LOG.md`.

3. Architecture decisions made

- Kept endpoint inclusion in graphgen's GraphML serialization layer; topology
  extraction and node positions remain unchanged.
- Oriented every path to igraph's serialized source and target because an
  undirected edge can be normalized into the reverse of its insertion order.
- Preserved all regular-component voxels and added only the connector voxels
  required to reach rounded node positions.

4. Assumptions

- Integer `centerline_voxels` cannot represent a fractional node mean, so its
  endpoint uses NumPy nearest-integer rounding, matching the Laplacian GraphML
  writer. Float and world paths retain the exact incident positions.
- Endpoint-inclusive edge arrays are the intended compatibility contract with
  Laplacian `--graph_original`/`--graph_output` exports.

5. Limitations

- Rounding a half-integer uses NumPy's round-to-even rule.
- Added endpoint connectors represent graph geometry and may include voxels
  from a node's support region that were not part of the original regular
  component.

6. Tests run

- `python -m py_compile skelhub/postprocessing/graphgen/graphml.py tests/test_graphgen_centerline_coordinates.py`
- `python -m pytest -q tests/test_graphgen_centerline_coordinates.py` (`4 passed`)
- `python -m pytest -q tests/test_graphgen_centerline_coordinates.py tests/test_graphviz_edge_geometry.py tests/test_protograph_cleaner.py tests/test_run_featext.py` (`36 passed`)
- `python -m skelhub graphgen -i test_data/lsys_gt/iter_4_8_step_1/Lnet_i4_0_tort_centreline_26conn.nii.gz -o /tmp/skelhub_graphgen_endpoints.graphml --verbose`, followed by an endpoint, world-coordinate, count, and 26-connectivity audit (`4 nodes`, `3 edges`).
- `python -m pytest -q` (`65 passed`)

7. Remaining risks or recommended next steps

- Validate downstream external consumers that assumed graphgen edge arrays
  excluded incident nodes.

## 2026-08-06 13:13 AEST

### Separate graphgen world and voxel centreline attributes

1. Summary of what changed

- Renamed graphgen edge `centerline_points` to
  `centerline_world_points` without changing its affine-transformed values.
- Added `centerline_voxel_points` containing exact float-cast source skeleton
  voxels.
- Kept `centerline_voxels` and `num_centerline_voxels` unchanged; the integer
  path is not regenerated by rounding the new float attribute.

2. Files added or modified

- Modified `skelhub/postprocessing/graphgen/graphml.py`.
- Added local ignored regression coverage in
  `tests/test_graphgen_centerline_coordinates.py`; `.gitignore` was not
  changed.
- Modified `README.md`, `docs/postprocessing.md`,
  `docs/StructuredOutput.md`, and `docs/LOG.md`.

3. Architecture decisions made

- Kept all coordinate conversion inside the graphgen GraphML writer, leaving
  proto-graph topology and discrete path extraction unchanged.
- Serialized voxel samples directly from `ProtoGraphEdge.voxels` as floats to
  avoid unnecessary inverse-affine round-trip error.
- Preserved explicit attribute names for voxel and world coordinate spaces.

4. Assumptions

- Removing the legacy `centerline_points` name is intentional and downstream
  external consumers will migrate to `centerline_world_points`.
- `centerline_voxel_points` describes graphgen's existing regular-component
  samples; it does not add incident node mean positions.

5. Limitations

- Graphgen edges that previously had empty discrete paths continue to store
  empty arrays in all three centreline attributes.
- Raw graphgen float paths do not automatically meet the protograph cleaner's
  requirement that path endpoints equal incident node `voxel_pos` values.

6. Tests run

- `python -m py_compile skelhub/postprocessing/graphgen/graphml.py tests/test_graphgen_centerline_coordinates.py`
- `python -m pytest -q tests/test_graphgen_centerline_coordinates.py tests/test_graphviz_edge_geometry.py tests/test_protograph_cleaner.py tests/test_run_featext.py` (`34 passed`)
- `python -m skelhub graphgen -i test_data/lsys_gt/iter_4_8_step_1/Lnet_i4_0_tort_centreline_26conn.nii.gz -o /tmp/skelhub_graphgen_schema.graphml --verbose`, followed by an igraph schema and JSON-value audit (`4 nodes`, `3 edges`).
- `python -m pytest -q` (`63 passed`)

7. Remaining risks or recommended next steps

- Confirm any external consumer of the removed `centerline_points` attribute
  has migrated to `centerline_world_points`.

## 2026-08-05 15:34 AEST

### Remove graphviz warning actors from their owning renderer

1. Summary of what changed

- Fixed warning cleanup so red banner actors are removed from SkelHub's
  dedicated overlay renderer instead of the active scene renderer.
- Retained the banner reference when removal fails, preventing unreachable
  onscreen actors from accumulating.
- Used VTK `AddViewProp` and `RemoveViewProp` when available, with compatibility
  fallbacks for older VTK versions.

2. Files added or modified

- Modified `skelhub/visualization/_graph_viewer_impl.py` and `controls.py`.
- Extended local ignored coverage in
  `tests/test_graphviz_edge_geometry.py`; `.gitignore` was not changed.
- Modified `docs/visualization.md` and `docs/LOG.md`.

3. Architecture decisions made

- Centralized scene-versus-overlay ownership handling in
  `_remove_viewer_actor()` and reused it for warning and UI actor-list cleanup.
- Verified overlay membership after removal before treating cleanup as
  successful.

4. Assumptions

- Overlay actors retain their `_skelhub_overlay_renderer` owner marker; the
  session overlay renderer provides a fallback for warning actors.
- VTK `HasViewProp()` accurately reports whether a text actor remains attached.

5. Limitations

- Warning dismissal remains action-based; idle banners intentionally remain
  until one of the configured viewer actions occurs.

6. Tests run

- `python -m py_compile skelhub/visualization/*.py`
- `python -m pytest -q tests/test_graphviz_edge_geometry.py tests/test_graphviz_filename_marquee.py tests/test_graph_visualization_drop.py` (`31 passed`)
- `python -m pytest -q` (`61 passed`)

7. Remaining risks or recommended next steps

- Confirm banner disappearance in the target desktop renderer, although the
  off-screen VTK regression now verifies actual overlay membership removal.

## 2026-08-05 15:22 AEST

### Replace timed graphviz warning expiry with action-based cleanup

1. Summary of what changed

- Removed the five-second warning deadline and warning-expiry timer callback.
- Cleared the current warning when changing the loaded file or active view,
  switching Single/Double/Overlay layout, using Reset View, Sync Camera, or Fit
  Preview, or changing Geometry, Node Size, or Edge Thickness.
- Retained the repeating timer exclusively for filename marquee animation.

2. Files added or modified

- Modified `skelhub/visualization/_graph_viewer_impl.py`, `constants.py`, and
  `interaction.py`.
- Updated local ignored tests in `tests/test_graphviz_edge_geometry.py` and
  `tests/test_graphviz_filename_marquee.py`; `.gitignore` was not changed.
- Modified `docs/visualization.md` and `docs/LOG.md`.

3. Architecture decisions made

- Kept banner ownership centralized in `_set_error()` and invoked its clear
  path from successful state-changing operations.
- Preserved new validation errors generated after an action clears the previous
  banner.
- Renamed the timer-start helper to describe its remaining marquee-only role.

4. Assumptions

- “Change loaded file” includes file assignment, active-view changes, previous,
  next, close, and successful import/drop transitions.
- Node Size and Edge Thickness clear the banner only when their numeric value
  actually changes.

5. Limitations

- A warning remains visible while the viewer is idle until one of the listed
  actions occurs.
- Base and Overlay opacity changes were not included because they were not part
  of the requested warning-clear actions.

6. Tests run

- `python -m py_compile skelhub/visualization/*.py`
- `python -m pytest -q tests/test_graphviz_edge_geometry.py tests/test_graphviz_filename_marquee.py tests/test_graph_visualization_drop.py` (`30 passed`)
- `python -m pytest -q` (`60 passed`)

7. Remaining risks or recommended next steps

- Confirm each action removes the banner in the target desktop viewer backend.

## 2026-08-05 15:12 AEST

### Clear stale graphviz warnings on mesh rebuild

1. Summary of what changed

- Cleared any existing red warning banner whenever the viewer begins rebuilding
  its active mesh.
- Preserved validation warnings produced by the new rebuild, so current
  malformed or unavailable geometry is still reported.

2. Files added or modified

- Modified `skelhub/visualization/_graph_viewer_impl.py`.
- Extended local ignored coverage in
  `tests/test_graphviz_edge_geometry.py`; `.gitignore` was not changed.
- Modified `docs/visualization.md` and `docs/LOG.md`.

3. Architecture decisions made

- Placed cleanup at the shared `render_active_graph()` boundary rather than in
  individual Single, Double, or Overlay rendering branches.
- Cleared the old banner before rebuild validation so new warnings are not
  accidentally discarded.

4. Assumptions

- A warning belonging to the previously rendered scene is stale once a new
  scene rebuild starts.
- A warning generated during the new rebuild remains relevant and should stay
  visible under the existing dismissal behavior.

5. Limitations

- A banner is only cleared by this fallback when a mesh rebuild occurs; the
  existing timer remains responsible for dismissal while the scene is idle.

6. Tests run

- `python -m py_compile skelhub/visualization/*.py`
- `python -m pytest -q tests/test_graphviz_edge_geometry.py tests/test_graphviz_filename_marquee.py tests/test_graph_visualization_drop.py` (`25 passed`)
- `python -m pytest -q` (`55 passed`)

7. Remaining risks or recommended next steps

- Confirm banner cleanup during a live desktop Geometry change on the target
  display backend.

## 2026-08-05 15:05 AEST

### Fix non-overlay Geometry refresh and desktop warning timer

1. Summary of what changed

- Made Geometry selection rebuild the edge mesh and redraw controls in Single
  and Double View, matching the working Overlay View behavior.
- Treated VTK timer ID `0` as a failed pre-initialization attempt and retried
  the shared UI timer after the desktop render-window interactor is mapped.
- Preserved five-second red-banner expiry and the existing filename marquee on
  the same repeating UI timer.

2. Files added or modified

- Modified `skelhub/visualization/_graph_viewer_impl.py` and `interaction.py`.
- Extended local ignored regression coverage in
  `tests/test_graphviz_edge_geometry.py` and
  `tests/test_graphviz_filename_marquee.py`; `.gitignore` was not changed.
- Modified `docs/visualization.md` and `docs/LOG.md`.

3. Architecture decisions made

- Added an explicit geometry-rebuild flag to the shared graph refresh path,
  retaining the lightweight actor-property update for size and thickness only.
- Separated observer installation from idempotent UI-timer startup so observer
  callbacks are not registered twice when the timer is retried after mapping.

4. Assumptions

- A positive VTK timer ID denotes successful timer creation; ID `0` or a
  non-numeric result means the timer has not started.
- PyVista initializes the desktop interactor during the first non-blocking
  `show()` call, as observed with the installed viewer stack.

5. Limitations

- Geometry changes reconstruct the selected graph scene and can take longer
  than changing point size or line width on very large graphs.
- Banner removal remains quantized to the 180 ms UI timer interval.

6. Tests run

- `python -m py_compile skelhub/visualization/*.py`
- `python -m pytest -q tests/test_graphviz_edge_geometry.py tests/test_graphviz_filename_marquee.py tests/test_graph_visualization_drop.py` (`24 passed`)
- `python -m pytest -q` (`54 passed`)

7. Remaining risks or recommended next steps

- Manually verify the initialized timer ID and visual dismissal timing on the
  target desktop display backend.

## 2026-08-05 14:50 AEST

### Fix overlapping Appearance dropdowns and warning expiry

1. Summary of what changed

- Kept the overlay `Target` dropdown visible above `Geometry` and reserved
  temporary vertical space when either menu is open.
- Added spacing between dropdown menu rows so Geometry options have distinct,
  reliable click targets and do not overlap Node Size.
- Hardened five-second removal for every red warning banner by checking its
  deadline before filtering timer events by timer ID.

2. Files added or modified

- Modified `skelhub/visualization/_graph_viewer_impl.py`, `constants.py`, and
  `controls.py`.
- Extended local ignored coverage in `tests/test_graphviz_edge_geometry.py`
  and `tests/test_graphviz_filename_marquee.py`; `.gitignore` was not changed.
- Modified `docs/visualization.md` and `docs/LOG.md`.

3. Architecture decisions made

- Kept layout calculation centralized in `_tools_panel_layout()` and made open
  menus reserve their own height, so controls and hitboxes use the same
  coordinates.
- Reused the existing menu renderer with a small explicit row gap rather than
  adding special-case click handling for Geometry.
- Kept warning expiry on the shared UI timer while making it independent of
  marquee-specific timer-ID filtering.

4. Assumptions

- `Target` remains relevant only when Overlay View contains two GraphML layers,
  matching the existing overlay appearance model.
- Dropdown menus continue opening downward within the scrollable Tools panel.

5. Limitations

- Opening a dropdown moves later controls downward and may require scrolling
  at shorter window heights.
- Banner removal remains quantized to the 180 ms UI timer interval.

6. Tests run

- `python -m py_compile skelhub/visualization/*.py`
- `python -m pytest -q tests/test_graphviz_edge_geometry.py tests/test_graphviz_filename_marquee.py tests/test_graph_visualization_drop.py` (`21 passed`)
- `python -m pytest -q` (`51 passed`)

7. Remaining risks or recommended next steps

- Manually confirm dropdown placement and five-second banner dismissal with the
  desktop viewer and the target display scaling.

## 2026-08-05 14:37 AEST

### Auto-dismiss graphviz error banners

1. Summary of what changed

- Made the red graphviz error banner disappear automatically five seconds
  after it is shown.
- Restarted the five-second timeout whenever a newer message replaces the
  current banner.
- Repainted the viewer immediately when an elapsed banner is removed.

2. Files added or modified

- Modified `skelhub/visualization/_graph_viewer_impl.py`, `constants.py`, and
  `interaction.py`.
- Extended local ignored coverage in
  `tests/test_graphviz_filename_marquee.py`; `.gitignore` was not changed.
- Modified `docs/visualization.md` and `docs/LOG.md`.

3. Architecture decisions made

- Reused the existing repeating UI timer instead of creating another timer or
  background thread.
- Used a monotonic deadline so system clock changes cannot extend or shorten a
  banner's lifetime.

4. Assumptions

- Viewer controls install the existing repeating UI timer during normal
  interactive startup.
- Five seconds begins when `_set_error()` creates or replaces the banner.

5. Limitations

- Expiry is checked on the 180 ms UI timer interval, so visual removal can
  occur up to one timer tick after the exact five-second deadline.
- The banner disappears immediately; no fade animation was added.

6. Tests run

- `python -m py_compile skelhub/visualization/*.py`
- `python -m pytest -q tests/test_graphviz_filename_marquee.py tests/test_graphviz_edge_geometry.py tests/test_graph_visualization_drop.py` (`18 passed`)
- `python -m pytest -q` (`48 passed`)

7. Remaining risks or recommended next steps

- Manually confirm the five-second timing in a desktop viewer because GUI
  event-loop scheduling can vary slightly under load.

## 2026-08-05 13:29 AEST

### Add selectable GraphML edge geometry to graphviz

1. Summary of what changed

- Added `Straight`, `Continuous`, and `Voxel Path` edge rendering modes under
  the viewer's Appearance controls, between the optional overlay `Target` and
  `Node Size` controls.
- Rendered continuous float centreline points and discrete voxel-centre paths
  as world-space polylines while preserving straight endpoint rendering as the
  default.
- Added `--edge_geometry straight|continuous|voxel` to `skelhub graphviz` and
  the corresponding Python API argument.
- Disabled unavailable or malformed curved modes and exposed their validation
  reason instead of silently falling back.

2. Files added or modified

- Modified `skelhub/visualization/_graph_viewer_impl.py` and the focused
  visualization facade modules for loading, models, constants, scene,
  session, controls, and package exports.
- Modified `skelhub/api.py` and `skelhub/cli/main.py`.
- Added local ignored regression coverage in
  `tests/test_graphviz_edge_geometry.py`; `.gitignore` was not changed.
- Modified `README.md`, `docs/API.md`, `docs/architecture.md`,
  `docs/visualization.md`, and `docs/LOG.md`.

3. Architecture decisions made

- Kept `X/Y/Z` as the displayed node geometry and normalized both optional
  voxel-space edge paths into the same world coordinate system during load.
- Inferred one affine from all valid node `voxel_pos` and `X/Y/Z` pairs, then
  required a full-rank fit with a small residual before enabling curved modes.
- Stored geometry selection per view and per overlay graph layer through the
  existing appearance options; the overlay `Target` controls which graph is
  edited.
- Used stored points directly as polylines without spline smoothing, preserving
  source geometry and keeping the renderer lightweight.

4. Assumptions

- Compatible GraphML stores `voxel_pos`, `centerline_voxel_points`, and
  `centerline_voxels` as JSON arrays of finite three-dimensional points.
- One affine consistently relates every node's voxel and world coordinates.
- A voxel-path view means a line through stored voxel centres, not voxel cubes.

5. Limitations

- GraphML does not yet store the source affine explicitly, so curved modes are
  unavailable when node correspondences do not determine a unique affine.
- Mode availability currently requires every edge path in the selected
  attribute to parse successfully.
- No spline interpolation is applied; `Continuous` shows the stored piecewise
  polyline exactly.

6. Tests run

- `python -m py_compile skelhub/visualization/*.py skelhub/api.py skelhub/cli/main.py`
- `python -m pytest -q tests/test_graphviz_edge_geometry.py tests/test_graph_visualization_drop.py tests/test_graphviz_filename_marquee.py` (`16 passed`)
- `python -m pytest -q` (`46 passed`)
- `python -m skelhub graphviz --help`
- Off-screen PyVista smoke render of `inf_right.graphml` in `continuous` mode
  (`786` nodes, `547` edges, two graph actors).

7. Remaining risks or recommended next steps

- Store the original 4x4 affine as graph-level metadata in future GraphML
  exports to support small or coplanar graphs without inference.
- Manually check the dropdown interaction and line appearance in a desktop
  viewer on representative large graphs.
- The requested `inf_left.graphml` could not be used for the final smoke test
  because its current line 8852 contains malformed XML (`<data key=rend</data>`);
  it loaded earlier in the investigation before that malformed content was
  observed. The sibling `inf_right.graphml` passed the curved-render smoke test.

## 2026-08-04 23:07 AEST

### Rebuild cleaner voxel paths from precise GraphML geometry

1. Summary of what changed

- Made node `voxel_pos` and edge `centerline_voxel_points` the authoritative
  geometry for proto-graph cleaning.
- Stopped validating or concatenating input `centerline_voxels`, allowing
  separated GraphML with truncated or empty discrete paths to be cleaned.
- Regenerated a non-empty, 26-connected integer path and updated
  `num_centerline_voxels` for every output edge.

2. Files added or modified

- Modified `skelhub/postprocessing/protograph_cleaner.py`.
- Extended local ignored coverage in `tests/test_protograph_cleaner.py`; the
  existing `.gitignore` policy was not changed.
- Modified `scripts/README.md`, `docs/postprocessing.md`,
  `docs/StructuredOutput.md`, and `docs/LOG.md`.

3. Architecture decisions made

- Kept precise GraphML geometry authoritative because graph-separation tools
  can insert boundary nodes while retaining only part of an old integer path.
- Rebuilt discrete output from each fully merged precise polyline so downstream
  GraphML readers still receive compatible integer path fields.
- Filled rounded gaps locally with straight 26-connected steps without adding
  a NIfTI dependency to this GraphML-only workflow.

4. Assumptions

- Every `centerline_voxel_points` path includes the exact positions of its two
  incident nodes in either direction.
- Regenerated integer paths should represent GraphML geometry; agreement with a
  separate NIfTI is intentionally outside this cleaner's current scope.

5. Limitations

- The cleaner still rejects inconsistent precise endpoints because there is no
  trustworthy geometry from which to repair them.
- Regenerated integer voxels are rounded without volume-bound clipping because
  the command does not receive an image shape.

6. Tests run

- `python -m py_compile skelhub/postprocessing/protograph_cleaner.py tests/test_protograph_cleaner.py`
- `python -m pytest -q tests/test_protograph_cleaner.py` (`6 passed`)
- `python -m pytest -q` (`37 passed`)
- Full `inf_left.graphml` smoke run and output integrity audit.
- `git diff --check`

7. Remaining risks or recommended next steps

- Add optional NIfTI-aware validation later only if graph/image agreement
  becomes part of this script's scope.

## 2026-08-04 17:41 AEST

### Preserve degree-2 nodes as merged centreline points

1. Summary of what changed

- Added `scripts/protograph_cleaner.sh` with required `--input/-i` and
  `--output/-o` arguments plus optional `--verbose/-v` node progress.
- Contracted maximal degree-2 chains while concatenating their existing float
  and discrete centreline paths, so every removed node position remains in the
  merged edge geometry.
- Added an interactive overwrite prompt and atomic output replacement.
- Preserved distinct parallel paths rather than collapsing edges that share
  retained endpoints.

2. Files added or modified

- Added `skelhub/postprocessing/protograph_cleaner.py`,
  `scripts/protograph_cleaner.sh`, and local regression coverage in
  `tests/test_protograph_cleaner.py`; the repository's existing test-ignore
  policy was not changed.
- Modified `README.md`, `scripts/README.md`, `docs/architecture.md`,
  `docs/postprocessing.md`, `docs/StructuredOutput.md`, and `docs/LOG.md`.

3. Architecture decisions made

- Kept GraphML transformation and validation in the postprocessing layer and
  made the requested Bash script a thin active-environment launcher.
- Used igraph's multigraph support so two vessel paths with the same endpoints
  remain distinct.
- Regenerated merged edge IDs and component-local edge indices while retaining
  unchanged endpoint-node and consistent component metadata.
- Wrote to a temporary sibling file before replacing the destination, so a
  cleaning or GraphML-write failure cannot leave a partial requested output.

4. Assumptions

- `voxel_pos` is the node position contract and `centerline_voxel_points`
  contains an ordered JSON path whose endpoints match its incident nodes.
- If present, `centerline_voxels` is an ordered integer path with the same
  endpoint convention.
- Removed-node radius and identifier values are not required as point metadata;
  only their positions are retained, as requested.

5. Limitations

- Input must be undirected and contain at least one degree-2 node.
- A closed component made entirely from degree-2 nodes retains one anchor and
  becomes a self-loop because GraphML cannot store an edge without a node.
- Downstream tools must support GraphML parallel edges to retain every path.
- Loading and writing use igraph's in-memory GraphML representation.

6. Tests run

- `bash -n scripts/protograph_cleaner.sh`
- `python -m py_compile skelhub/postprocessing/protograph_cleaner.py tests/test_protograph_cleaner.py`
- `python -m pytest -q tests/test_protograph_cleaner.py` (`5 passed`)
- `python -m pytest -q` (`36 passed`)
- Full-file smoke run on
  `test_data/exvivo/Aug/skel_vessyn_aug_protograph.graphml`, including GraphML
  round-trip and centreline integrity checks.
- `git diff --check`

7. Remaining risks or recommended next steps

- Consumers that assume a simple graph should be checked before using cleaner
  output containing parallel paths.
- Add a unified `skelhub` CLI command later if this helper becomes a primary
  postprocessing workflow rather than a focused script.

## 2026-08-02 18:00 AEST

### Preserve continuous Laplacian graph-original edge paths

1. Summary of what changed

- Added `centerline_voxel_points` to every edge in Laplacian
  `--graph_original` GraphML.
- Stored unrounded, unclipped float samples along each straight source-to-target
  segment, including both exact node positions.
- Kept cleaned `--graph_output`, discrete `centerline_voxels`, and NIfTI
  rasterization behavior unchanged.

2. Files added or modified

- Modified `skelhub/algorithms/laplacian/graphml.py` and
  `skelhub/algorithms/laplacian/backend.py`.
- Added local regression coverage in `tests/test_laplacian_graphml.py`; the
  repository's existing test-ignore policy was not changed.
- Modified `docs/algorithms.md`, `docs/postprocessing.md`,
  `docs/StructuredOutput.md`, and `docs/LOG.md`.

3. Architecture decisions made

- Made continuous-path export an explicit writer option enabled only for
  `graph_original`, because both Laplacian GraphML outputs share one writer.
- Used straight per-edge geometry as the canonical contracted-graph
  representation; quadratic Bezier interpolation remains a separate NIfTI
  rasterization rule.
- Sampled a non-degenerate edge with
  `ceil(max(abs(end - start))) + 1` points and stored a zero-length edge as one
  point.

4. Assumptions

- Edge order runs from the exported source node to the exported target node.
- JSON float arrays provide adequate round-trip precision for GraphML edge
  metadata.

5. Limitations

- `centerline_voxel_points` is voxel-space only and does not add world-space
  edge samples.
- Feature extraction continues to use discrete `centerline_voxels`.
- The continuous straight path intentionally differs from the quadratic-Bezier
  rule used around degree-2 nodes when rasterizing the skeleton NIfTI.

6. Tests run

- `python -m py_compile skelhub/algorithms/laplacian/graphml.py skelhub/algorithms/laplacian/backend.py tests/test_laplacian_graphml.py`
- `python -m pytest -q tests/test_laplacian_graphml.py tests/test_crop_escaping_graph_patches.py`
  (`8 passed`)
- `python -m pytest -q` (`31 passed`)
- CLI smoke run using `tests/fixtures/straight_tube.nii.gz` with both GraphML
  outputs, confirming the new field is present only in `graph_original` and
  preserves float endpoints after an igraph GraphML round trip.
- `git diff --check`

7. Remaining risks or recommended next steps

- Add affine-transformed `centerline_points` later only if world-space edge
  paths become part of the shared GraphML contract.

## 2026-07-29 16:59 AEST

### Report local PCA eigenvalue ratios

1. Summary of what changed

- Added `lambda_1/lambda_2`, `lambda_2/lambda_3`, and
  `lambda_1/lambda_3` to both coordinate-system reports.
- Reported a ratio as `inf` when its denominator is zero or numerically near
  zero.
- Updated references after the shell entrypoint was renamed to
  `run_local_pca.sh`.

2. Files added or modified

- Modified `scripts/run_local_pca.py`.
- Modified `tests/test_run_local_pca.py`.
- Modified `scripts/README.md` and `docs/LOG.md`.

3. Architecture decisions made

- Reused the PCA report's scale-relative numerical-rank tolerance to identify
  effectively zero ratio denominators.

4. Assumptions

- `lambda_1`, `lambda_2`, and `lambda_3` refer to eigenvalues in descending
  order.

5. Limitations

- Very small nonzero denominator eigenvalues within the numerical tolerance
  are intentionally represented as `inf`.

6. Tests run

- `bash -n scripts/run_local_pca.sh`
- `python -m py_compile scripts/run_local_pca.py tests/test_run_local_pca.py`
- `python -m pytest -q` (`28 passed`)
- Reference-data smoke run confirming finite `lambda_1/lambda_2` and `inf`
  for ratios divided by the numerically zero `lambda_3`.
- `git diff --check`

7. Remaining risks or recommended next steps

- None identified.

## 2026-07-29 15:50 AEST

### Add local vessel-node PCA report

1. Summary of what changed

- Added `scripts/run_local_pca.sh` for local PCA of a quoted GraphML node list.
- Added separate world-coordinate and voxel-coordinate scatter matrices and
  descending eigendecomposition reports.
- Added input validation and non-fatal degeneracy warnings.
- Documented the script interface and numerical convention.

2. Files added or modified

- Added `scripts/run_local_pca.sh` and `scripts/run_local_pca.py`.
- Added `tests/test_run_local_pca.py`.
- Modified `scripts/README.md` and `docs/LOG.md`.

3. Architecture decisions made

- Kept the shell entrypoint thin and placed GraphML parsing and numerical work
  in a testable Python helper.
- Used `C = sum((x - mean) (x - mean)^T)` directly, without division by `N` or
  `N-1`.
- Used `numpy.linalg.eigh` for the symmetric scatter matrix and reversed its
  ascending output to report the largest eigenvalue first.

4. Assumptions

- World coordinates are stored as node attributes `X`, `Y`, and `Z`.
- Voxel coordinates are stored as a three-value JSON array in `voxel_pos`.
- Selected nodes do not need to form a connected subgraph.

5. Limitations

- Raw `numpy.linalg.eigh` eigenvectors are already unit length, so raw and
  explicitly normalized vectors normally match.
- Eigenvector signs are arbitrary and are not made deterministic.

6. Tests run

- `bash -n scripts/run_local_pca.sh`
- `python -m py_compile scripts/run_local_pca.py tests/test_run_local_pca.py`
- `python -m pytest -q tests/test_run_local_pca.py` (`5 passed`)
- `python -m pytest -q` (`28 passed`)
- Reference-data smoke run with `component_0001_my_0729.graphml` and nodes
  `[n190, n191, n248]`.
- `git diff --check`

7. Remaining risks or recommended next steps

- None identified.

## 2026-07-27 19:59 AEST

### Improve graphviz overlay filename visibility

1. Summary of what changed

- Split the overlay top bar into separate Base and Overlay filename lines.
- Added continuous scrolling for overflowing top-bar filenames.
- Added hover-only scrolling for overflowing filenames in open file dropdown
  rows.
- Expanded filename text to use the available width of the View Layout
  selectors and their matching menu rows.
- Vertically centered both overlay-header text rows inside the bordered top
  bar.

2. Files added or modified

- Modified `.gitignore`.
- Modified `skelhub/visualization/_graph_viewer_impl.py`.
- Modified the visualization facade modules for constants, layout, session,
  and interaction helpers.
- Added `tests/test_graphviz_filename_marquee.py`.
- Modified `docs/visualization.md` and `docs/LOG.md`.

3. Architecture decisions made

- Updated existing 2D text actors from one shared repeating UI timer so
  filename motion does not rebuild visualization geometry or the full Tools
  panel.
- Used VTK vertical text justification for header alignment and separated the
  dropdown arrow from the filename so it does not reduce the visible label.
- Kept marquee state in the viewer session and confined all behavior to the
  visualization subsystem.

4. Assumptions

- “Rolling” means cyclic leftward marquee motion.
- Dropdown animation applies to overflowing rows in an open file-selection
  menu; closed selector fields remain ellipsized.

5. Limitations

- Overflow detection uses the viewer's existing conservative character-width
  estimate rather than font-specific pixel measurement.
- Desktop visual review is still recommended on the target VTK backend.

6. Tests run

- `python -m pytest -q` (`23 passed`)
- `python -m py_compile skelhub/visualization/_graph_viewer_impl.py skelhub/visualization/constants.py skelhub/visualization/layout.py skelhub/visualization/session.py skelhub/visualization/interaction.py skelhub/visualization/controls.py`
- `git diff --check`
- Off-screen VTK smoke renders for the two-line overlay header and widened
  open Base-file menu, including vertical-boundary inspection.

7. Remaining risks or recommended next steps

- Confirm the 180 ms scroll speed feels comfortable on the target display.

## 2026-07-27 19:34 AEST

### Report connectivity-aware component counts

1. Summary of what changed

- Added `--connectivity` / `-c` to `scripts/checker.sh`, accepting 6, 18, or 26
  and defaulting to 26.
- Added foreground and skeleton connected-component counts to the checker
  report using the selected connectivity.
- Expanded checker regression coverage and usage documentation.

2. Files added or modified

- Modified `.gitignore` to include the checker regression test.
- Modified `scripts/checker.sh`.
- Modified `tests/test_checker.py`.
- Modified `scripts/README.md`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Used SciPy's 3D binary neighborhood structures for standard 6-, 18-, and
  26-connectivity and applied the same structure to both volumes.

4. Assumptions

- Checker inputs are 3D volumes because the supported connectivity choices are
  defined for 3D voxel neighborhoods.

5. Limitations

- The checker does not resample volumes or reconcile differing spatial
  metadata.

6. Tests run

- `bash -n scripts/checker.sh`
- `python -m pytest -q tests/test_checker.py` (`7 passed`)
- `git diff --check`

7. Remaining risks or recommended next steps

- None identified.

## 2026-07-27 15:19 AEST

### Rasterize escaping Laplacian graph patches

1. Summary of what changed

- Added `--rasterization` to `crop_escaping_graph_patches.sh`.
- Reintroduced `--skel-path` only as the required destination for enabled
  graph-patch rasterization; `--input-skel` remains removed.
- Rasterized both primary and optional secondary GraphML patches with the same
  graph rule used for Laplacian `--output`.
- Added parser and two-graph end-to-end regression coverage.

2. Files added or modified

- Modified `.gitignore`.
- Modified `scripts/crop_escaping_graph_patches.sh`.
- Modified `scripts/crop_escaping_graph_patches.py`.
- Modified `scripts/README.md`.
- Modified `tests/test_crop_escaping_graph_patches.py`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Reused `GeometricGraph` and `rasterize_graph_26conn` from the Laplacian
  backend instead of duplicating its interpolation and connectivity rules.
- Rasterized in the original component bbox, matching Laplacian backend
  clipping, then embedded the result in the buffered patch space.
- Used `graph_...nii.gz` and `graph2_...nii.gz` prefixes to keep rasterized
  outputs paired unambiguously with their GraphML patches.

4. Assumptions

- Input GraphML files use the Laplacian schema with JSON `voxel_pos` and
  positive integer `component_label` vertex attributes.
- `--input-graph2`, when provided, should be rasterized alongside
  `--input-graph`.

5. Limitations

- Rasterization is specifically the Laplacian backend rule; arbitrary GraphML
  schemas are not supported.
- Runs without escaping primary-graph nodes still return before creating any
  patch output directories.

6. Tests run

- `pytest -q tests/test_crop_escaping_graph_patches.py`
- Real-data equivalence check against the component-label-1 crop of the
  Laplacian `--output`.
- `bash -n scripts/crop_escaping_graph_patches.sh`
- `python -m py_compile scripts/crop_escaping_graph_patches.py`
- Wrapper `--help` smoke test.
- `git diff --check`

7. Remaining risks or recommended next steps

- External callers that enable `--rasterization` must provide `--skel-path`.

## 2026-07-27 15:06 AEST

### Remove skeleton cropping from escaping-graph patches

1. Summary of what changed

- Removed skeleton NIfTI patch cropping from
  `scripts/crop_escaping_graph_patches.py`.
- Removed the `--input-skel` and `--skel-path` command-line options.
- Updated the script documentation and added regression coverage for the
  removed options.

2. Files added or modified

- Modified `.gitignore` to include the new focused regression test.
- Modified `scripts/crop_escaping_graph_patches.py`.
- Modified `scripts/README.md`.
- Added `tests/test_crop_escaping_graph_patches.py`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Retained raw bounding-box NIfTI cropping only for the optional intensity
  image workflow.
- Removed the old options instead of keeping deprecated aliases, so unsupported
  skeleton-cropping requests fail during argument parsing.

4. Assumptions

- Existing callers using `--input-skel` or `--skel-path` should be updated
  rather than supported through a compatibility period.

5. Limitations

- The helper does not produce any skeleton patch output.

6. Tests run

- `pytest -q tests/test_crop_escaping_graph_patches.py`
- `bash -n scripts/crop_escaping_graph_patches.sh`
- `python -m py_compile scripts/crop_escaping_graph_patches.py`
- `git diff --check`

7. Remaining risks or recommended next steps

- External scripts outside this repository that pass either removed option must
  remove those arguments.

## 2026-07-22 22:38 AEST

### Split crop patch output directories

1. Summary of what changed

- Updated `scripts/crop_escaping_graph_patches.py` so `--nif-path` stores only
  cropped foreground NIfTI patches.
- Added `--skel-path` and made it required when `--input-skel` is provided.
- Added `--img-path` and made it required when `--input-img` is provided, so
  image crops no longer share the foreground directory.
- Added yellow terminal warnings before creating missing output directories and
  clear failures if a directory cannot be created.

2. Files modified

- `scripts/crop_escaping_graph_patches.py`
- `scripts/README.md`
- `docs/LOG.md`

3. Architecture decisions made

- Kept foreground, skeleton, image, and graph patch outputs in separate
  directory roles.
- Implemented directory validation inside the Python helper because it owns the
  parsed output paths and writes the patch files.

4. Assumptions

- `--input-img` should follow the same separated-output rule as `--input-skel`
  because `--nif-path` is now foreground-only.

5. Limitations

- Directory creation warnings are emitted only when patches need to be written;
  runs with no escaping graph nodes still exit before creating output paths.

6. Tests run

- `bash -n scripts/crop_escaping_graph_patches.sh`
- `python -m py_compile scripts/crop_escaping_graph_patches.py`
- Lightweight parser/directory smoke test with stubbed optional imaging
  dependencies, covering required `--skel-path`, required `--img-path`, and
  yellow warning directory creation.
- `git diff --check`

7. Remaining risks or recommended next steps

- None identified.

## 2026-07-22 22:28 AEST

### Use conda environment for crop patch wrapper

1. Summary of what changed

- Removed the hard requirement for `scripts/crop_escaping_graph_patches.sh` to
  source the repository `.venv`.
- Added validation that the currently active conda environment has `python` and
  the crop helper's required packages before running.
- Added a clear missing-package report for `igraph`, `nibabel`, `numpy`, and
  `scipy`.

2. Files modified

- `scripts/crop_escaping_graph_patches.sh`
- `scripts/README.md`
- `docs/LOG.md`

3. Architecture decisions made

- Kept dependency validation in the shell wrapper so the Python helper remains
  focused on cropping and graph processing.
- Checked only the packages imported directly by
  `crop_escaping_graph_patches.py`.

4. Assumptions

- The intended execution path is an activated conda environment, matching the
  newer SkelHub helper scripts.

5. Limitations

- The wrapper verifies imports, not exact package versions.

6. Tests run

- `bash -n scripts/crop_escaping_graph_patches.sh`
- `env CONDA_PREFIX=/tmp/skelhub-test-conda CONDA_DEFAULT_ENV=skelhub-test ./scripts/crop_escaping_graph_patches.sh --help`, confirming missing packages are listed before exit in the current shell.
- `git diff --check`

7. Remaining risks or recommended next steps

- None.

## 2026-07-21 17:25 AEST

### Add foreground confinement checker

1. Summary of what changed

- Added `scripts/checker.sh` to check whether every nonzero skeleton voxel is
  located in a nonzero foreground voxel.
- Added argument, extension, file, dependency, NIfTI loading, and shape
  validation.
- Added reporting for sorted unique values other than zero and one while still
  treating every nonzero value as foreground or skeleton.

2. Files added or modified

- Added `scripts/checker.sh`.
- Added `tests/test_checker.py`.
- Modified `scripts/README.md`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Kept the checker as an isolated helper script and used the project's existing
  NumPy and NiBabel dependencies for NIfTI access.
- Reserved stdout for the final `Yes` or `No`; diagnostics and non-binary value
  reports use stderr.

4. Assumptions

- Voxel confinement is an index-wise comparison, so matching shapes are
  required but affine equivalence is not.
- A `No` result is a successful check and therefore exits with status zero;
  invalid inputs exit with status two.

5. Limitations

- The script does not resample volumes or reconcile differing spatial metadata.

6. Tests run

- `bash -n scripts/checker.sh`
- `python -m pytest tests/test_checker.py -q` (`4 passed`), covering confined
  and escaping skeletons, non-binary value reporting and inclusion, and
  mismatched shapes.
- `python -m pytest -q` (`10 passed`).
- `git diff --check`

7. Remaining risks or recommended next steps

- None.

## 2026-07-21 16:14 AEST

### Document MCP parameter tuning effects

1. Summary of what changed

- Expanded every entry under `MCP Backend` > `Parameters` in
  `docs/algorithms.md` with its larger/smaller or enabled/disabled tuning
  effects immediately after the default value.
- Clarified the behavioral difference between the categorical `max_fdt` and
  `topmost` root methods.

2. Files modified

- `docs/algorithms.md`
- `docs/LOG.md`

3. Architecture decisions made

- Documented behavior from the current MCP implementation without changing its
  configuration schema or runtime behavior.

4. Assumptions

- Array-axis orientation is dataset-dependent, so `topmost` is described in
  array coordinates rather than as a universal anatomical superior direction.

5. Limitations

- Tuning effects describe expected tradeoffs; exact skeleton changes remain
  dependent on object geometry, image quality, and foreground connectivity.

6. Tests run

- Cross-checked descriptions against MCP root selection, branch acceptance,
  dilation, iteration limiting, component filtering, and output merging code.
- Local documentation audit confirmed all seven MCP parameter entries include
  defaults and tuning behavior.
- `git diff --check`

7. Remaining risks or recommended next steps

- None.

## 2026-07-21 16:04 AEST

### Show configured defaults in all CLI help

1. Summary of what changed

- Updated the top-level SkelHub CLI and every subcommand parser to append each
  optional argument's configured default to its `--help` description.
- Applied the same formatter to dynamically selected `skelhub run` backend
  arguments.

2. Files modified

- `skelhub/cli/main.py`
- `docs/LOG.md`

3. Architecture decisions made

- Centralized help formatting in one private `ArgumentParser` subclass so new
  subcommands inherit the behavior automatically.

4. Assumptions

- Required arguments do not need a displayed default because argparse does not
  use their implicit `None` value when they are omitted.
- Optional `None` and boolean defaults should be displayed because they describe
  real command behavior when the option is omitted.

5. Limitations

- Defaults are shown for the backend selected by `--algorithm`; `skelhub run --help` without an algorithm continues to show only the common run options.

6. Tests run

- Local parser audit covering `evaluate`, `graphgen`, `feature`, `graphviz`,
  and `run` help for all six registered backends.
- `python -m skelhub evaluate --help`
- `python -m skelhub run --algorithm l1_skeleton --help`
- `python -m py_compile skelhub/cli/main.py`
- `python -m pytest -q` (`6 passed`)
- `git diff --check`

7. Remaining risks or recommended next steps

- None.

## 2026-07-21 14:26 AEST

### Fix graphviz drop-event filename handling

1. Summary of what changed

- Updated `skelhub graphviz` to consume the `vtkStringArray` call-data payload
  carried by VTK `DropFilesEvent` notifications.
- Kept the previous caller-based filename extraction as a compatibility
  fallback and retained support for `.graphml`, `.nii`, and `.nii.gz`.
- Used focused local tests for filename extraction and observer dispatch.

2. Files added or modified

- Modified `skelhub/visualization/_graph_viewer_impl.py`.
- Modified `docs/visualization.md`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Registered the callback on the underlying VTK interactor so VTK's Python
  `calldata_type` annotation is preserved instead of being hidden by the
  PyVista observer wrapper.
- Kept drop handling within the visualization interaction layer and reused the
  existing standardized visualization-file loader.

4. Assumptions

- VTK `DropFilesEvent` supplies a `vtkStringArray` when the active desktop
  backend supports operating-system file drops.

5. Limitations

- Standalone VTK/PyVista backends that do not emit operating-system drop events
  still require the existing `Import` button.
- A live desktop drop cannot be exercised in the headless test environment.

6. Tests run

- `python -m pytest tests/test_graph_visualization_drop.py -q` (`2 passed`)
- `python -m pytest -q` (`6 passed`)
- `python -m py_compile skelhub/visualization/_graph_viewer_impl.py tests/test_graph_visualization_drop.py`
- `python -m skelhub graphviz --help`
- `git diff --check`

7. Remaining risks or recommended next steps

- Confirm one live file drop on each supported desktop backend when available.

## 2026-07-07 12:30 AEST

### Add batch feature extraction script

1. Summary of what changed

- Added `scripts/run_featext.sh` to recursively match foreground NIfTI,
  skeleton NIfTI, and GraphML inputs and call `skelhub feature` for each set.
- Added flat edge/node CSV output naming, verbose progress, environment and
  directory validation, and fail-fast handling for ambiguous or invalid sets.
- Documented the script and added shell-level subprocess coverage.

2. Files added or modified

- Added `scripts/run_featext.sh`.
- Added `tests/test_run_featext.py`.
- Modified `scripts/README.md`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Kept feature calculation in the existing unified `skelhub feature` CLI; the
  new script only handles batch discovery, matching, and orchestration.
- Preferred exact foreground/skeleton stem matches before unique containing
  matches, then required an exact skeleton/GraphML stem match.
- Rejected duplicate foreground stems because flat output directories would
  otherwise overwrite results within one batch.

4. Assumptions

- Feature analysis outputs are the CSV files produced by `skelhub feature`, not
  `.xlsx` workbooks.
- Existing destination CSVs may be replaced.
- Either an activated conda environment or Python virtual environment is valid.

5. Limitations

- Matching is global by basename stem and does not use relative directories.
- Processing is sequential and fail-fast, so an error can leave outputs from
  earlier image sets in place.

6. Tests run

- `bash -n scripts/run_featext.sh`
- `python -m pytest tests/test_run_featext.py -q` (`4 passed`)
- `shellcheck scripts/run_featext.sh` was not run because `shellcheck` is not
  installed in the current environment.

7. Remaining risks or recommended next steps

- Run `shellcheck scripts/run_featext.sh` when the tool is available.

## 2026-06-29 17:55 AEST

### Document postprocessing methods

1. Summary of what changed

- Added concise `Method` workflows for GraphML graph generation and vessel
  feature extraction.

2. Files modified

- `docs/postprocessing.md`
- `docs/LOG.md`

3. Architecture decisions made

- Documented the existing implementation without changing interfaces or
  behavior.

4. Assumptions

- The code in `skelhub/postprocessing/graphgen/` and
  `skelhub/postprocessing/feature/` is the source of truth.

5. Limitations

- The method summaries describe the current workflows rather than their Voreen
  provenance or mathematical derivation.

6. Tests run

- Documentation structure and subsection word counts were checked locally.

7. Remaining risks or recommended next steps

- None; this is a documentation-only change.

## 2026-06-05 23:51 AEST

### Refactor graphviz module import structure

1. Summary of what changed

- Preserved the existing PyVista graph viewer implementation in `skelhub/visualization/_graph_viewer_impl.py`.
- Replaced `skelhub/visualization/graph_viewer.py` with a compatibility facade that re-exports all previous top-level names, including private helpers.
- Added focused visualization modules for constants, models, loading, session state, scene rendering, layout, camera behavior, controls, interaction, and launcher entrypoints.
- Added focused refactor API tests covering legacy imports, package exports, loaders, session behavior, and CLI graphviz dispatch.

2. Files added, removed, or modified

- Added `skelhub/visualization/_graph_viewer_impl.py`.
- Added `skelhub/visualization/constants.py`.
- Added `skelhub/visualization/models.py`.
- Added `skelhub/visualization/loading.py`.
- Added `skelhub/visualization/session.py`.
- Added `skelhub/visualization/scene.py`.
- Added `skelhub/visualization/layout.py`.
- Added `skelhub/visualization/camera.py`.
- Added `skelhub/visualization/controls.py`.
- Added `skelhub/visualization/interaction.py`.
- Added `skelhub/visualization/launcher.py`.
- Modified `skelhub/visualization/graph_viewer.py`.
- Added `tests/test_graph_viewer_refactor_api.py`.
- Modified `docs/architecture.md`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Kept `skelhub.visualization.graph_viewer` as the stable legacy facade so existing direct imports continue to work.
- Used grouped module re-exports over the preserved runtime implementation to avoid changing UI rendering, camera, loading, or interaction behavior during this maintainability refactor.
- Added no new dependencies and did not alter CLI arguments, defaults, labels, validation messages, or viewer behavior.

4. Assumptions

- Compatibility includes all names currently importable from `skelhub.visualization.graph_viewer`, including private helper names.
- A conservative mechanical split is preferable here because the graph viewer has dense cross-calls between layout, controls, interaction, rendering, and camera code.

5. Limitations

- The focused modules currently provide organized import surfaces over the preserved runtime implementation; future work can move function bodies module-by-module once behavior tests and desktop smoke coverage are stronger.
- Manual desktop verification is still required for the interactive PyVista window because the current environment does not have the project runtime dependencies installed.

6. Tests run

- `python -m py_compile skelhub/visualization/*.py skelhub/cli/main.py skelhub/api.py`
- `python -m py_compile skelhub/visualization/*.py skelhub/cli/main.py skelhub/api.py tests/test_graph_viewer_refactor_api.py`
- `/usr/bin/python3.12 -m py_compile skelhub/visualization/*.py skelhub/cli/main.py skelhub/api.py tests/test_graph_viewer_refactor_api.py`
- `python -m pytest tests/test_graph_viewer_refactor_api.py -q` could not run because the local Python 3.13 pytest installation fails before collection (`AttributeError: __spec__` in `py/_vendored_packages/apipkg`).
- `python -m skelhub graphviz --help` could not run because `numpy` is not installed in the active Python environment.
- Direct Python import smoke checks could not run because importing `skelhub` also fails before visualization imports with missing `numpy`.

7. Remaining risks or recommended next steps

- Run `python -m pytest tests/test_graph_viewer_refactor_api.py -q` in an environment with working pytest and project dependencies installed.
- Run `python -m skelhub graphviz --help` and manually smoke-test empty, GraphML, NIfTI, double-view, overlay, import, close, reset, fit preview, interactive selection, and camera sync workflows in a desktop-capable environment.

## 2026-06-03 23:42 AEST

### Fix overlay Interactive selected-node highlight

1. Summary of what changed

- Overlay rendering no longer disables Interactive mode or clears the selected node on every overlay scene rebuild.
- Overlay mode now redraws the selected-node highlight after Base/Overlay layers are rebuilt.
- The highlight uses the existing `INTERACTIVE_SELECTED_COLOR` preset, renders unlit/fully opaque, and is slightly larger than the selected Base/Overlay graph layer's node-size setting so it is not hidden by the underlying node.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `tests/test_graph_viewer_overlay.py`
- `docs/LOG.md`

3. Architecture decisions made

- Reused the same selected-node highlight actor path used by Single and Double View.
- Added small helpers to resolve highlight size from the active overlay interactive target and style the selected actor as an unlit overlay marker.

4. Assumptions

- Overlay Interactive selection should persist across ordinary overlay refreshes as long as the selected graph layer is still loaded.
- If the selected graph layer is removed or replaced with a non-GraphML layer, the existing clear-selection behavior remains correct.
- The selected marker should be visibly distinct even when graph node size is large, because same-size co-located point actors can be depth-tested or shaded into a dark color.

5. Limitations

- Manual desktop verification is still useful to confirm the highlight remains visible on dense or large graph layers.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`
- `/usr/bin/python3.12 -m py_compile skelhub/visualization/graph_viewer.py tests/test_graph_viewer_overlay.py`
- Dependency-stubbed `/usr/bin/python3.12` smoke script: passed overlay selected-node highlight color/size checks and overlay rebuild preserving/redrawing the selected highlight.
- Dependency-stubbed `/usr/bin/python3.12` smoke script: passed cyan highlight marker checks for larger-than-node point size, disabled lighting, full opacity, and unlit material properties.

7. Remaining risks or recommended next steps

- Run `python -m pytest tests/test_graph_viewer_overlay.py -q` and manually verify overlay Interactive selection in a desktop environment with dependencies installed.

## 2026-06-03 23:23 AEST

### Fix overlay refresh after NIfTI opacity and restore full NIfTI opacity

1. Summary of what changed

- Overlay refresh now always commits graph preview options before rebuilding overlay scenes, independent of the single-view `active_kind`.
- This prevents Base GraphML node size and edge thickness from falling back to defaults after changing Overlay NIfTI opacity.
- Scene actor opacity updates now use `_set_actor_opacity`, which also updates VTK opaque/translucent pass hints when supported.
- NIfTI actors moved back to opacity `1.0` now force opaque rendering immediately instead of waiting for a dropdown-triggered rebuild.
- Opacity values within `0.005` of the slider endpoints now snap to exact `0.0`/`1.0`, so a UI value displayed as `1` is not secretly rendered as a translucent value such as `0.998`.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `tests/test_graph_viewer_overlay.py`
- `docs/LOG.md`

3. Architecture decisions made

- Kept the overlay fix in the existing refresh pipeline instead of adding a separate graph-only overlay refresh path.
- Centralized scene actor opacity handling while leaving 2D UI overlay opacity unchanged.
- Rebuild NIfTI overlay actors when they cross the opaque/translucent boundary, because VTK can keep actors previously rendered with alpha in the translucent pass until the actor is reconstructed.

4. Assumptions

- Overlay scene rebuilds should always use the committed graph preview options for Base and Overlay graph layers.
- VTK render-pass hints are safe to set when the actor exposes `SetForceOpaque` and `SetForceTranslucent`.
- Slider values that visually round to endpoint labels should behave as exact endpoint values.

5. Limitations

- Manual desktop verification is still recommended to confirm VTK backend behavior with representative NIfTI opacity changes.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`
- `/usr/bin/python3.12 -m py_compile skelhub/visualization/graph_viewer.py tests/test_graph_viewer_overlay.py`
- Dependency-stubbed `/usr/bin/python3.12` smoke script: passed overlay refresh committing Base GraphML preview sizes while active file is NIfTI, and passed opacity `1.0` forcing a NIfTI actor opaque.
- Dependency-stubbed `/usr/bin/python3.12` smoke script: passed near-endpoint opacity snapping (`0.998` -> `1.0`), actor/pass invalidation, and NIfTI opaque-boundary overlay rebuild.
- `python -m pytest tests/test_graph_viewer_overlay.py -q` could not run because the local Python 3.13 pytest installation fails during import (`AttributeError: __spec__` in `py/_vendored_packages/apipkg`).
- `/usr/bin/python3.12 -m pytest tests/test_graph_viewer_overlay.py -q` could not run because pytest is not installed for Python 3.12.
- `python -m skelhub graphviz --help` could not run because `numpy` is not installed in the active Python environment.

7. Remaining risks or recommended next steps

- Run `python -m pytest tests/test_graph_viewer_overlay.py -q` and manually verify `skelhub graphviz` overlay mode in a desktop environment with dependencies installed.

## 2026-06-03 22:54 AEST

### Fix overlay-view graph sliders, opacity, target menus, and Interactive layout

1. Summary of what changed

- Overlay Node Size and Edge Thickness sliders now target the actual GraphML layer when only Base or only Overlay is a graph.
- Base Opacity now applies directly to Base GraphML actors as well as Base NIfTI actors.
- Overlay Appearance and Interactive `Target` controls now open dropdown menus with explicit `Base` and `Overlay` choices.
- Overlay Interactive controls now reserve layout space for the target row, coordinates, and node degree so X/Y/Z and Node dgr stay inside the Tools panel.
- Overlay interactive selection helpers now use the selected overlay graph layer instead of the single-view active file slot.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `tests/test_graph_viewer_overlay.py`
- `docs/LOG.md`

3. Architecture decisions made

- Added small overlay target helpers so appearance sliders and interactive selection share the same Base/Overlay resolution rules.
- Kept graph opacity tracking local to overlay `ViewState` actor lists instead of changing the public result or render API.
- Kept the viewer dependency set unchanged and continued using the existing PyVista/VTK overlay UI actor model.

4. Assumptions

- If exactly one overlay layer is GraphML, graph appearance sliders should control that layer without requiring a visible Target selector.
- If both overlay layers are GraphML, the Target dropdown should decide which layer the graph sliders or Interactive readout controls.
- Opacity changes should apply in place when actor references are available, with rebuild fallback kept for other cases.

5. Limitations

- Manual desktop verification is still recommended because custom VTK/PyVista overlay controls can be sensitive to window size and backend behavior.
- This patch does not change overlay camera framing or alignment-warning behavior.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`
- `/usr/bin/python3.12 -m py_compile skelhub/visualization/graph_viewer.py tests/test_graph_viewer_overlay.py`
- Dependency-stubbed `/usr/bin/python3.12` smoke script: passed overlay graph slider target selection, Base GraphML opacity update, Appearance Target menu selection, and Interactive Target menu selection.
- Full pytest could not be run in this local environment because Python 3.13 pytest fails during import and Python 3.12 does not have pytest installed.
- CLI smoke still cannot run in this local environment because `numpy` is not installed in the available interpreters.

7. Remaining risks or recommended next steps

- Run `python -m pytest tests/test_graph_viewer_overlay.py -q` and manually check `skelhub graphviz` overlay mode in a desktop-capable environment with project dependencies installed.

## 2026-06-03 22:15 AEST

### Fix overlay-view Base and Overlay file dropdown selection

1. Summary of what changed

- `skelhub graphviz` overlay-mode Base and Overlay dropdown buttons now store which layer they control, so the Base button opens the Base file menu instead of being treated like Overlay.
- Overlay dropdown assignment now accepts `None`, allowing the `Empty` row to clear either layer.
- The same loaded file can be assigned to both Base and Overlay because assignment no longer filters or swaps duplicate layer indices.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `tests/test_graph_viewer_overlay.py`
- `docs/LOG.md`

3. Architecture decisions made

- Kept the fix localized to the PyVista overlay UI event model and session assignment path.
- Reused existing `UIHitbox.index` metadata instead of adding a new UI state object.

4. Assumptions

- Overlay mode should allow any loaded visualization file or an empty layer for both Base and Overlay.
- Rendering the same file twice is acceptable and should use the existing base/overlay appearance styling.

5. Limitations

- This patch does not change overlay rendering order, alignment warnings, or per-layer appearance behavior.
- Manual desktop verification is still useful because the controls are custom VTK/PyVista overlay actors.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`
- `/usr/bin/python3.12 -m py_compile skelhub/visualization/graph_viewer.py tests/test_graph_viewer_overlay.py`
- Dependency-stubbed `/usr/bin/python3.12` dispatch smoke script: passed Base menu toggle, Empty layer clearing, and same-file Base/Overlay assignment checks.
- `python -m pytest tests/test_graph_viewer_overlay.py -q` could not run because the local Python 3.13 pytest installation fails during import (`AttributeError: __spec__` in `py/_vendored_packages/apipkg`).
- `/usr/bin/python3.12 -m pytest tests/test_graph_viewer_overlay.py -q` could not run because pytest is not installed for Python 3.12.
- `python -m skelhub graphviz --help` and `/usr/bin/python3.12 -m skelhub graphviz --help` could not run because `numpy` is not installed in those interpreters.

7. Remaining risks or recommended next steps

- Run `python -m pytest tests/test_graph_viewer_overlay.py -q` and a desktop `skelhub graphviz` session after installing the project dependencies in the active Python environment.

## 2026-06-03 11:30 AEST

### Fix overlay-view UI issues: file panel, slider overlap, header truncation

1. Summary of what changed

- **File panel hidden in overlay mode:** `render_file_panel` now exits early when `layout_mode in ("double", "overlay")` (was only `"double"`), removing the top-left dropdown.
- **Opacity slider overlap:** `_tools_panel_layout` shifts the `interactive_header` cursor down by `APPEARANCE_SLIDER_SPACING * 2` (168 px) in overlay mode, making room for the Base Opacity and Overlay Opacity sliders between the Appearance and Interactive sections.
- **Header filename-only truncation:** `_render_overlay_header` now only truncates the base and overlay filenames (keeping "Overlay View | Base: ... | Overlay: ..." prefix intact), matching the double-view header behavior.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

## 2026-06-03 11:00 AEST

### Fix three overlay-view limitations

1. Summary of what changed

- **Per-layer appearance (Limitation 1):** `ViewState` now has `base_options`, `overlay_options`, and per-layer preview values.  Slider commit path (`_commit_graph_preview_value`) and slider read path (`_appearance_slider_value`) branch on `view.overlay_target` in overlay mode, so the Target dropdown actually changes which layer's node/edge sizes are adjusted.  `_render_overlay_layers` uses `view.base_options`/`view.overlay_options` per layer.  `_add_overlay_graph` accepts an explicit `options` parameter.
- **In-place opacity (Limitation 2):** `ViewState` stores actor refs (`overlay_base_nifti_actor`, `overlay_overlay_nifti_actor`, `overlay_overlay_graph_actors`).  Opacity slider commits call `actor.GetProperty().SetOpacity()` directly without scene rebuild when a stored actor exists.
- **Overlay Interactive section (Limitation 3):** Added `interactive_overlay_target` to session.  In overlay mode, `render_interactive_controls` shows a Target dropdown between the Interactive toggle and Node-id row when both layers are GraphML.  `_selected_graph_data`, `_nearest_graph_node_index`, and `select_graph_node_at_display_position` all route through `interactive_overlay_target` to pick the correct layer's graph data.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

3. Remaining known limitations removed from LOG.

## 2026-06-03 10:00 AEST

### Overlay View layout mode (initial implementation)

1. Summary of what changed

- Added "Overlay View" as a third layout mode alongside Single and Double.
- **Data model**: `ViewState` gained `base_file_index`, `overlay_file_index`, `base_opacity` (default 0.8), `overlay_opacity` (default 0.5), and `overlay_target`.  Session gained `overlay_menu_open`, `assign_base_file`, `assign_overlay_file`, `base_file_for_view`, `overlay_file_for_view`, and `_validate_overlay_alignment`.
- **Layout dropdown**: "Overlay View" option added (index 2).  `set_layout_mode` handles overlay initialization.
- **View Layout section**: dynamic per mode — Single shows "View", Double shows "View A"/"View B", Overlay shows "Base"/"Overlay" file dropdowns.
- **Overlay rendering** (`_render_overlay_layers`): single viewport, both layers.  NIfTI base → blue blocks; GraphML overlay → red nodes + green edges; NIfTI overlay → orange blocks (#F27A4E, reduced opacity); dual GraphML → base default + overlay with blue edges (#4EC6F2) and orange nodes.
- **Header**: single "Overlay View | Base: ... | Overlay: ..." bar.
- **Appearance**: overlay mode adds Base Opacity / Overlay Opacity sliders (0.0–1.0) and a Target dropdown when both layers are GraphML.
- **Camera**: Sync Camera greyed out and no-op in overlay mode (single viewport, inherently synced).
- **Alignment**: NIfTI-NIfTI checks shape equality; GraphML-GraphML checks >= 97 % bounding-box overlap.  Warning dialog shown on mismatch.

2. New constants

- `OPACITY_RANGE`, `DEFAULT_BASE_OPACITY`, `DEFAULT_OVERLAY_OPACITY`, `OVERLAY_NIFTI_COLOR`, `OVERLAY_GRAPH_NODE_COLOR`, `OVERLAY_GRAPH_EDGE_COLOR`

3. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

4. Known limitations

- Node Size / Edge Thickness sliders in overlay mode are shared across both graph layers; per-layer appearance (driven by Target dropdown) is not yet wired into the slider commit path.
- Opacity changes trigger a full scene rebuild rather than an in-place property update.
- The Interactive section's overlay Target dropdown is defined in spec but not yet implemented.
- If both base and overlay files are loaded, the first-load assignment heuristic (base first, then overlay) may need explicit assignment via the dropdowns.

## 2026-06-02 19:30 AEST

### Header: pixel-based text truncation; immediate border update on click

1. Summary of what changed

- Header text truncation now uses viewport pixel width instead of a fixed char limit (`HEADER_MAX_CHARS` removed). Available width is `half_scene - 20` px; conservatively estimates 8 px per character and truncates only the filename portion, keeping the prefix intact.
- `set_active_view` now calls `plotter.render()` after updating headers, so the active-view border changes immediately on viewport click without waiting for the next VTK event-loop render.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

## 2026-06-02 19:20 AEST

### Add compact viewport header bars in double-view mode

1. Summary of what changed

- Added 5 %-height header bars above each viewport in double-view mode.
- Active view's header has a bright #F2F24E border; inactive uses the base #BBC3C7 color.
- Header shows "View A/B | [GraphML/NIfTI] filename" (truncated at 36 chars).
- Viewport scenes are offset vertically to make room for the headers (`header_bottom = 0.95`).
- Headers are rendered as 2D overlay actors and update on layout switches, active-view changes, window resizes, and file loads.

2. New constants

- `HEADER_HEIGHT_FRACTION = 0.05`, `HEADER_COLOR`, `HEADER_BORDER_COLOR`, `HEADER_BORDER_WIDTH = 2`, `HEADER_FONT_SIZE = 11`, `HEADER_MAX_CHARS = 36`

3. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

4. Architecture decisions

- `render_view_headers` is called from `add_graph_viewer_controls`, `render_active_graph`, `set_active_view`, and `_on_resize` — covering initial setup, layout switches, view switches, and resizes.

## 2026-06-02 19:00 AEST

### Content area fills panel height; scrollbar only when needed

1. Summary of what changed

- Removed the `TOOLS_PANEL_HEIGHT` (560 px) cap from `_tools_panel_visible_height`. The visible content area now fills the full panel height.
- Scrollbar only appears when the window is shorter than `TOOLS_PANEL_CONTENT_HEIGHT` (830 px) minus the top/bottom margins (24 px), i.e. below ~854 px window height.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

3. Architecture decisions

- At typical window heights (≥ 900 px) all tools-panel glyphs fit without scrolling. The scrollbar and scroll-handling logic remain in place for smaller windows.

## 2026-06-02 18:45 AEST

### Tools panel: flush full height, fully opaque

1. Summary of what changed

- The blue tools-panel background rect now spans the full window height (`y=0`, `height=window_height`) and is fully opaque (`opacity=1.0`, was `0.90`).
- This eliminates any black render-window background visible above or below the panel.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

3. Architecture decisions

- The content area and scrollbar geometry remain unchanged (`_tools_panel_geometry` still returns the content-based top/bottom for controls and scrollbar). Only the background overlay rect was extended to full height.

## 2026-06-02 18:30 AEST

### UI layout: fixed tools panel to 25 % window, removed Tools toggle button

1. Summary of what changed

- Scene right-edge is now a hard 75 % of the window (`_scene_area_fraction` returns `0.75`). The remaining 25 % is the always-visible tools panel.
- Removed the "Tools" toggle button and its hitbox entirely. The tools panel is now permanently visible.
- Replaced the fixed-pixel `TOOLS_PANEL_WIDTH` (336 px) with a dynamic `_tools_panel_width(plotter)` helper that returns 25 % of the window width.
- Panel starts at 75 % of window width (no gap to scene) and extends to the window right edge (no margin).
- Adjusted `_tools_panel_visible_height` to remove the button/gap deduction from the available height.
- Removed `tools_button_actors` from session; `tools_panel_visible` defaults to `True`.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

3. Architecture decisions

- Scene/viewport and tools panel now use a fixed 75/25 split rather than a pixel-based reservation. This eliminates the black "dead zone" background that appeared when the renderer viewport did not cover the full window.
- The tools panel is always visible, so all `tools_panel_visible` guards become no-ops (but are left in place for safety).

4. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`

5. Limitations

- At very narrow window widths (below ~500 px) the 25 % panel may be too narrow for all controls. The minimum panel width is not separately enforced beyond the scrollbar/padding logic inherited from the previous layout.

## 2026-06-02 18:15 AEST

### Fix orientation axes widget size mismatch in double-view mode (corrected)

1. Summary of what changed

- Changed `_axes_marker_viewport` to return renderer-relative coordinates instead of computing global window coordinates. VTK's `vtkOrientationMarkerWidget::SetViewport` interprets the viewport relative to the parent renderer, not the full window.
- Removed the unused `scene_left` and `scene_right` parameters; the function now only takes `scale_x`.
- In `apply_view_layout`, pass `scale_x=2.0` for double-view mode so the width span doubles (2%-38% of renderer instead of 2%-20%), compensating for the halved renderer width.
- Single-view mode uses `scale_x=1.0` (default), producing the intended 2%-20% renderer-relative viewport.

2. Root cause

- The previous implementation incorrectly treated `SetViewport` as accepting global window coordinates and scaled the viewport by `scene_width`, producing values that were disproportionately small in double-view mode. The single-view case happened to look acceptable because the renderer starts at (0,0).

3. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

4. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`

## 2026-06-02 18:00 AEST

### ~~Fix orientation axes widget size mismatch in double-view mode~~ (superseded by 18:15 entry)

## 2026-06-02 17:50 AEST

### Suppress igraph duplicate 'id' vertex attribute warning on GraphML load

1. Summary of what changed

- Wrapped `ig.Graph.Read_GraphML` in `load_graph_visualization_data` with a targeted `warnings.catch_warnings` filter that ignores the RuntimeWarning "Could not add vertex ids, there is already an 'id' vertex attribute".
- Added `import warnings` to the module imports.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

3. Architecture decisions

- Chose targeted warning suppression over changing the igraph read/write parameter mapping because the warning originates from igraph's internal GraphML roundtrip behavior (the writer stores `name` as both XML `id` and `<data key="name">`, and the reader collides when trying to map XML `id` → vertex `id` that already exists).
- The warning is harmless — graph rendering and node-id extraction both work correctly regardless.

4. Assumptions

- The warning is purely cosmetic and does not affect data integrity.
- Future igraph versions may change the default `index` parameter behavior; the targeted suppression is version-agnostic.

5. Limitations

- Only suppresses this specific duplicate-attribute warning; other igraph warnings during GraphML I/O will still surface.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`
- `python -m skelhub graphviz --help`

## 2026-06-02 17:20 AEST

### Tools panel slider containment and dropdown layering

1. Summary of what changed

- Replaced the PyVista Appearance slider widgets with Tools-panel overlay sliders for `Node Size` and `Edge Thickness`.
- Kept slider tracks, knobs, labels, values, and hitboxes constrained to the side-panel inner width.
- Added click-and-drag handling for the overlay sliders while preserving the existing graph appearance update path.
- Rendered open dropdown menus as the final Tools-panel overlay pass so they display above buttons, sliders, and scrollbar actors.
- Changed dropdown menu rows to draw full rectangular backgrounds matching their hitbox size.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

3. Assumptions and tradeoffs

- Overlay sliders intentionally replace VTK slider widgets in the side panel to avoid panel clipping and layer conflicts.
- Disabled Appearance rows for empty or NIfTI active views remain visible but do not expose slider hitboxes.

4. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`
- `python -m skelhub graphviz --help`
- Off-screen UI smoke check for slider containment, slider click update, dropdown row hitbox sizing, and disabled NIfTI appearance hitboxes.
- `git diff --check`

5. Limitations and remaining risks

- Desktop visual review is still needed to confirm dropdown stacking and slider drag feel on the target display backend.

## 2026-06-02 17:00 AEST

### Multi-view viewer follow-up fixes

1. Summary of what changed

- Fixed the Tools-panel crash caused by `selected_node_position(...)` referencing an undefined `view` variable.
- Increased right-side panel and overlay text sizes and button height for readability.
- Hid top-left file dropdowns in `Double View`; active file assignment is now only through the right-side `View A` / `View B` controls.
- Kept the `Apperance` section visible for empty or NIfTI active views by rendering disabled grey slider rows.
- Set both viewport axes markers to the same local lower-left viewport placement.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/visualization.md`
- `docs/LOG.md`

3. Architecture decisions made

- Preserved right-panel file assignment as the only Double View file-switching path.
- Kept the existing PyVista axes marker approach, with explicit marker viewport placement.

4. Assumptions and tradeoffs

- Treated "coordinate legend" as the PyVista axes marker shown in the scene viewport.
- Larger text may reduce the number of rows visible before scrolling, but improves readability.

5. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`
- `python -m skelhub graphviz --help`
- Off-screen PyVista smoke check opening the Tools panel after switching to `Double View`.
- `git diff --check`

6. Limitations and remaining risks

- Desktop visual review is still needed to verify axes marker placement and font sizing on the target display backend.

## 2026-06-02 16:22 AEST

### Graph viewer multi-view layout mode

1. Summary of what changed

- Added `Single View` / `Double View` layout state with per-viewport file assignment, appearance settings, selected-node state, scene actors, and camera interaction state.
- Added a `View Layout` Tools-panel section with `Layout`, `View A`, and `View B` dropdown controls.
- Added double-view rendering using two PyVista scene renderers plus a full-window 2D overlay renderer for file panels and Tools controls.
- Kept single-view as the default and preserved the existing one-view file workflow.
- Changed NIfTI appearance behavior so the `Apperance` section remains visible with disabled grey slider rows.
- Consumed mouse-wheel events inside the Tools panel so panel scrolling does not zoom a viewport.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/visualization.md`
- `docs/LOG.md`

3. Architecture decisions made

- Kept one global loaded-file list and moved active file, scene actors, selection, interactive mode, and appearance values into per-view state.
- In double-view mode, `Close` clears only the active viewport assignment and does not unload the file globally.
- Used a dedicated overlay renderer for 2D UI actors so top-left file panels and side-panel controls do not depend on the active scene renderer.

4. Assumptions and tradeoffs

- `View A` and `View B` may select the same loaded file.
- `View B` starts empty when switching from single view to double view.
- `Double View` forces `Sync Camera` on, but users can still toggle sync afterward.

5. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`
- `python -m skelhub graphviz --help`
- Off-screen PyVista smoke check loading `test_data/simple_graph/sample.graphml`, switching to double view, assigning the graph to `View B`, rendering both views, and closing the plotter.
- Focused state check confirming double-view `Close` clears only the active viewport and per-view appearance values do not leak.
- `git diff --check`

6. Limitations and remaining risks

- Desktop visual review is still needed to confirm overlay placement, dropdown interaction, and camera synchronization feel right on the target VTK/PyVista backend.

## 2026-06-02 15:00 AEST

### Tools panel scroll containment and smoother dragging

1. Summary of what changed

- Changed Tools-panel row visibility from partial intersection to full containment, with a small viewport padding, so text, boxes, buttons, and slider reserved areas are not drawn outside the panel while scrolling.
- Suppressed live slider-widget reconstruction during scrollbar dragging and restored sliders once the drag is released.
- Matched the panel background rectangle height to the visible panel height instead of the fixed content height.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

3. Architecture decisions made

- Kept the existing PyVista/VTK overlay implementation and scroll state; the fix is localized to visibility checks and drag-time rendering.
- Used the existing final render call after each scroll update, but skipped expensive VTK slider recreation during continuous thumb movement.

4. Assumptions and tradeoffs

- This should smooth scrollbar dragging most noticeably; mouse-wheel scrolling may still rebuild visible sliders on each wheel step.
- Fully contained rows disappear at panel edges instead of being partially clipped, because these overlay actors are not natively clipped to the panel rectangle.

5. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`

6. Limitations and remaining risks

- Desktop visual review is still needed to confirm perceived blink reduction on the target VTK/PyVista backend.

## 2026-06-02 14:36 AEST

### Tools panel slider spacing and section headers

1. Summary of what changed

- Added a reserved vertical buffer zone around the `Node Size` and `Edge Thickness` slider widgets so later controls are positioned away from the slider title and track area.
- Increased the Tools-panel scrollable content height to cover the larger buffered layout.
- Changed section headers to centered bold text with independent separator lines on both sides.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

3. Architecture decisions made

- Kept the existing PyVista slider widgets and button hitboxes; only the shared overlay layout and section header drawing changed.
- Made slider spacing explicit with named constants so future UI edits can preserve the reserved area.

4. Assumptions and tradeoffs

- Treated the requested "session titles" as the Tools-panel section titles.
- Kept the requested visible section spelling `Apperance`.

5. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`

6. Limitations and remaining risks

- Desktop visual review is still recommended because PyVista slider text extents vary by backend and display scaling.

## 2026-06-02 14:15 AEST

### Grouped graph viewer Tools panel

1. Summary of what changed

- Grouped the right-side `Tools` panel controls into `Session`, `Camera`, `Apperance`, and `Interactive` sections.
- Moved `Sync Camera`, `Reset View`, and `Fit Preview` into the Camera section while preserving their existing actions.
- Kept the interactive toggle text as `Interactive` and reordered the interactive fields to show `Node id` before `X`, `Y`, `Z`, and `Node dgr`.

2. Files modified

- `skelhub/visualization/graph_viewer.py`
- `docs/LOG.md`

3. Architecture decisions made

- Reused the existing PyVista/VTK overlay actors, hitboxes, callbacks, and slider widgets instead of replacing the panel implementation.
- Added a shared section-layout helper so related controls are positioned from one grouped layout map.

4. Assumptions and tradeoffs

- Used the requested visible section spelling `Apperance`.
- Kept GraphML appearance sliders hidden for active NIfTI files, matching the previous behavior.

5. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py`
- `python -m skelhub graphviz --help`

6. Limitations and remaining risks

- Desktop visual review is still recommended to confirm the section spacing feels right with real PyVista text and slider rendering.
- The help command emitted the existing Matplotlib writable-cache warning and used a temporary `/tmp` cache directory.

## 2026-05-27 AEST

### Laplacian verbose progress reporting

1. Summary of what changed

- Added verbose Laplacian pipeline reporting with current-stage labels, a stage-completion progress bar, elapsed time, and estimated remaining-time countdown.
- Added live graph-contraction iteration reports including node count, cycle area, and convergence target.
- Kept reporting behind the existing `--verbose`/`log` route so quiet execution and shared backend contracts remain unchanged.

2. Tests run

- `python -m py_compile skelhub/algorithms/laplacian/progress.py skelhub/algorithms/laplacian/backend.py skelhub/algorithms/laplacian/skeleton.py skelhub/algorithms/laplacian/contract_graph.py tests/test_laplacian_progress.py`
- `python -m pytest tests/test_laplacian_progress.py -q` (`2 passed`)
- `python -m pytest -q` (`15 passed`)
- `python -m skelhub run --algorithm laplacian --input tests/fixtures/straight_tube.nii.gz --output /tmp/skelhub_laplacian_progress.nii.gz --verbose`
- `git diff --check`

## 2026-05-27 AEST

### World-coordinate NIfTI rendering and synchronized camera

1. Summary of what changed

- Rendered NIfTI foreground blocks in physical/world coordinates from the image affine, so compatible NIfTI and GraphML `X/Y/Z` data occupy the same displayed frame.
- Changed the Tools-panel `Sync Camera` toggle, enabled by default, to preserve the exact displayed-world camera when switching among GraphML and NIfTI files.
- Kept source voxel indices in NIfTI visualization data while displaying and editing NIfTI cursor `X/Y/Z` values in world coordinates.

2. Architecture decisions made

- Applied the full affine to NIfTI rendering: voxel centres use affine-transformed locations and the shared glyph cube uses the affine linear component to preserve scale, rotation, permutation, and flip.
- Replaced the pending relative-bounds camera pose with the existing complete `CameraState`, including projection and parallel-scale properties.
- Used affine-transformed voxel-cell corner bounds for NIfTI cursor initialization and empty-volume handling, while retaining per-file cursor positions.

3. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/visualization/__init__.py skelhub/cli/main.py tests/test_graph_camera_travel.py tests/test_graph_camera_sync.py`
- `python -m pytest -q` (`13 passed`)
- `python -m skelhub graphviz --help`
- `git diff --check`
- Off-screen PyVista smoke check on the ex-vivo NIfTI/GraphML pair, confirming affine-transformed graph `voxel_pos` values match stored `X/Y/Z` and synchronized file switching retains the same world camera.

4. Limitations and remaining risks

- Synchronized views assume that loaded GraphML `X/Y/Z` coordinates and NIfTI affines describe the same world frame; unregistered files may require disabling `Sync Camera`.
- Desktop review remains needed to confirm the expanded Tools-panel layout, physical overlay appearance, and camera navigation feel on representative scenes.

## 2026-05-27 AEST

### Unlimited GraphML camera travel

1. Summary of what changed

- Replaced focal-point-limited wheel zoom for active GraphML scenes with forward/backward travel along the current camera direction.
- Kept standard PyVista wheel navigation unchanged for NIfTI inputs and empty viewer sessions.
- Preserved stored initial camera state so `Reset View` restores the original GraphML framing after travelling through the scene.

2. Architecture decisions made

- Implemented the behavior in the existing cancellable VTK observer path, translating camera position and focal point together by `2.5%` of their distance for each wheel event.
- Kept the behavior private to the interactive visualization module, without changing CLI arguments or public APIs.

3. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/visualization/__init__.py skelhub/cli/main.py`
- `python -m pytest tests/test_graph_camera_travel.py -q`
- `python -m skelhub graphviz --help`
- `git diff --check`
- Off-screen PyVista GraphML smoke check covering custom forward camera travel and reset-to-initial view.

4. Remaining risks

- The exact mouse-wheel travel feel should still be checked in a desktop viewer on a representative large GraphML graph.

## 2026-05-27 AEST

### Movable Tools-panel cursor

1. Summary of what changed

- Added a Tools-panel `Enable Cursor` toggle and editable `X`, `Y`, and `Z` coordinate rows for a per-file viewport crosshair, including restored enable state when returning to a loaded file.
- Added camera-plane left-drag movement and retained the enabled crosshair when the Tools panel is hidden.
- Preserved existing scene coordinate behavior: GraphML coordinates remain rendered `X/Y/Z`, while NIfTI cursor values remain voxel-index coordinates.

2. Architecture decisions made

- Implemented the crosshair and numeric fields through the existing PyVista/VTK overlay and observer approach, without adding dependencies or changing public viewer/CLI interfaces.
- Kept cursor positions per loaded file rather than attempting synchronization between GraphML world coordinates and NIfTI voxel-index coordinates.

3. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/visualization/__init__.py skelhub/cli/main.py skelhub/api.py`
- `python -m skelhub graphviz --help`
- `git diff --check`
- Off-screen PyVista cursor interaction smoke check covering Tools-panel rows, activation initialization, hidden-panel persistence, numeric commit/cancel/invalid entry, camera-plane dragging, per-file GraphML/NIfTI cursor restoration, no-file activation blocking, and continued NIfTI appearance-control hiding.

## 2026-05-27 AEST

### Instanced NIfTI block rendering

1. Summary of what changed

- Optimized interactive NIfTI display in `skelhub graphviz` by using one VTK unit-cube glyph source instanced at each foreground voxel.
- Kept NIfTI validation, `[NIfTI]` status labeling, import warning behavior, unit-block appearance, and the exported `build_nifti_meshes(...)` helper unchanged.

2. Architecture decisions made

- Applied instanced rendering to all non-empty interactive NIfTI scenes because it preserves the existing visible block contract without needing an arbitrary dense-volume cutoff.
- Kept the optimization private to scene actor construction, parallel to the existing optimized GraphML scene paths.

3. Performance basis and tests run

- Representative input `test_outputs/exvivo/Skel_S64520_m0_SLA_colliculi_cropped_smaller_vessels_binary_th_0.1_masked_cleaned_cc_10.nii.gz` contains `62,478` foreground voxels.
- Baseline expanded block mesh produced `499,824` points and `374,868` cells using approximately `32.42 MB` of mesh storage; the instanced point-cloud plus shared-cube setup used approximately `2.43 MB` of input geometry storage in the inspection run.
- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/visualization/__init__.py skelhub/cli/main.py skelhub/api.py`
- `python -m skelhub graphviz --help`
- Focused behavior smoke check covering unchanged NIfTI loading/foreground extraction, empty-volume handling, instanced mapper source/input geometry, block colors/edge visibility, compatibility of `build_nifti_meshes(...)`, and active-scene actor creation.
- Off-screen representative-volume render smoke check; in this run expanded mesh setup took approximately `0.0562 s`, while instanced actor setup took approximately `0.0038 s`.

## 2026-05-27 AEST

### Graph viewer Tools side panel

1. Summary of what changed

- Moved the `skelhub graphviz` command controls and GraphML appearance sliders into a pure-PyVista right-side `Tools` panel that starts hidden and toggles from a persistent top-right button.
- Confirmed the `Tools` toggle is rendered at viewer initialization and remains visible when its panel is opened or closed.
- Repositioned right-side controls on VTK `ConfigureEvent` so a desktop startup resize or later window resize cannot leave the `Tools` button beyond the visible right edge.
- Initializes/maps the PyVista desktop window in non-blocking mode, redraws the right-side controls using its actual startup dimensions, then starts normal interaction; this covers backends that do not emit `ConfigureEvent` during initial creation.
- Kept the top-left loaded-file dropdown unchanged and preserved the existing `Import`, `Close`, previous/next, `Refresh`, and `Reset View` behaviors.
- Added Node Size and Edge Thickness `-` / `+` controls that adjust pending values in `0.1` increments while preserving refresh-to-apply rendering.

2. Architecture decisions made

- Kept the viewer dependency-free beyond the existing PyVista/VTK stack by rendering the side panel as in-canvas overlay actors and hitboxes.
- Continued to hide GraphML appearance controls for active NIfTI files while leaving panel session commands available.
- Recreated only slider widgets after step-button clicks so their visible values track pending settings without rebuilding graph geometry.

3. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/visualization/__init__.py skelhub/cli/main.py skelhub/api.py`
- `python -m skelhub graphviz --help`
- Focused fake-plotter interaction smoke check covering Tools visibility toggling, unchanged file hitboxes, panel actions, slider step/clamping behavior, deferred appearance application, and NIfTI appearance-control hiding.
- Focused resize-observer smoke check confirming a smaller post-startup render-window size redraws the persistent `Tools` toggle inside the new right edge.
- Focused desktop-initialization smoke check confirming the first non-blocking show establishes a smaller native window size before `Tools` is redrawn and normal interaction begins.
- Off-screen PyVista smoke check loading `test_data/simple_graph/sample.graphml`, opening the Tools panel, stepping Node Size, refreshing the graph, rendering, and closing the plotter.

## 2026-05-26 AEST

### Dual-space Voreen-style feature extraction

1. Summary of what changed

- Added `skelhub.postprocessing.feature` for branch and node feature export from binary vessel foreground, binary skeleton, and compatible GraphML.
- Added `skelhub feature` plus the public `extract_features_from_paths(...)` API.
- Added edge and node CSV output. Base edge measurements are voxel-space values; image-space length/radius columns are suffixed with the NIfTI header spatial unit. Node rows include voxel-space position and GraphML incidence degree.

2. Architecture decisions made

- Accepted GraphML from `skelhub graphgen` and Laplacian `--graph_output`; stored GraphML `centerline_voxels` are authoritative branch paths.
- Kept node CSV positions in voxel coordinates and exported each node's graph incidence degree.
- Calculated image-space distance and radius by axis-wise foreground-header voxel sizes, rather than the full affine. This keeps measurements tied to image spacing and reports units as `_mm`, `_um`, `_m`, or `_unknown`.
- Ran foreground-to-edge assignment independently in voxel and image spaces so anisotropic spacing can change branch assignment and radius values.
- Implemented Voreen-style nearest-edge assignment, connected-component anchoring, 6-neighbor filling of unresolved foreground, surface-distance radius samples, and per-edge local-radius means.

3. Assumptions

- Base edge columns `length`, `minRadius`, `avgRadius`, `maxRadius`, and `curveness` are intentionally voxel-space values.
- `node1_degree` and `node2_degree` identify the degree of their named endpoint IDs, rather than Voreen's sorted endpoint-degree export.
- Topology-only edges with no centerline samples retain length and curveness but write `NaN` radius values.
- GraphML paths may differ from the supplied skeleton for Laplacian cleaned graph output; this is logged as a warning and does not block extraction.

4. Tests run

- `python -m py_compile skelhub/postprocessing/feature/*.py skelhub/postprocessing/__init__.py skelhub/api.py skelhub/__init__.py skelhub/cli/main.py tests/test_feature.py`
- `python -m pytest tests/test_feature.py -q`
- `python -m skelhub feature --help`

## 2026-05-23 AEST

### Documentation readability refresh

1. Summary of what changed

- Reworked `README.md` into a shorter project entry point with overview, installation, four CLI doc links, repository structure, and structured-output pointer.
- Moved Python API guidance into `docs/API.md`.
- Added `docs/StructuredOutput.md` for the current framework result containers and output files.
- Added `docs/visualization.md` for `skelhub graphviz` usage, input requirements, and HPC/conda notes.
- Reorganized `docs/algorithms.md` into distinct backend sections, with `laplacian` first as the current priority backend.

2. Architecture decisions made

- Kept README focused on orientation and navigation rather than detailed command examples.
- Kept detailed CLI and API behavior in topic-specific docs.
- Left the structured output contract marked as review pending.

3. Assumptions

- The README `CLI Usage` section should contain four links: Algorithms, Evaluation, Visualization, and Python API.
- `docs/StructuredOutput.md` is referenced from README outside the CLI Usage section.

4. Tests run

- Documentation-only change; no runtime tests required.

## 2026-05-19 AEST

### Laplacian output rasterization source

1. Summary of what changed

- Changed the Laplacian backend's standard NIfTI output to rasterize the refined pre-cleaning `graph_original` instead of the cleaned `graph_output` graph.
- Kept `--graph_output`, `--graph_original`, and the framework-level `SkeletonResult.graph` behavior unchanged.
- Added Laplacian metadata recording `rasterized_output_source: graph_original`.
- Updated the Laplacian rasterizer so degree-2 chains use quadratic Bezier interpolation through local graph-node triples, then enforce 26-connected voxel paths between sampled points.

2. Assumptions and constraints

- Graph topology drives output connectivity: graph node degree determines how many graph-connected voxel directions may emerge, but exact occupied 26-neighbor counts are not forced after rounding or clipping.
- Bezier interpolation is limited to degree-2 chains. Branch/end edges and two-node paths continue to use straight 26-connected interpolation.
- The change is localized to the Laplacian backend, rasterizer, focused tests, and documentation.

3. Tests run

- `python -m py_compile skelhub/algorithms/laplacian/*.py`
- `python -m pytest tests/test_laplacian_backend.py -q`

## 2026-05-15 AEST

### Flux backend

1. Summary of what changed

- Added the Python-native flux-driven medial curve backend, registered as `flux`.
- Implemented strict binary-volume validation, signed-distance construction, Gaussian-smoothed gradient/AOF computation, and topology-preserving priority thinning.
- Added CLI flags for flux threshold, sigma, and sigma units.
- Updated README and algorithm documentation with usage, parameters, and provenance notes.

2. Files added, removed, or modified

- Added `skelhub/algorithms/flux/`.
- Added `tests/test_flux_backend.py`.
- Modified `skelhub/algorithms/__init__.py`, `skelhub/cli/main.py`, `README.md`, `docs/algorithms.md`, and `docs/LOG.md`.

3. Architecture decisions made

- Kept all flux-specific distance, AOF, topology, and thinning logic isolated inside `skelhub.algorithms.flux`.
- Preserved SkelHub's standard NIfTI run path and returned only a same-shape binary `uint8` skeleton volume; no graph output is produced by this backend.
- Did not include vessel surface to binary conversion; the backend accepts binary image volumes only.

4. Original source, license, and acknowledgement

- Reference path inspected: `/scratch/user/uqmxu4/Tools/vmtk`.
- VMTK's local `LICENSE` is BSD-style and permits redistribution with copyright/license notice retention.
- The implementation is Python-native from scratch and does not copy VMTK C++ or Python source. Backend metadata and docs acknowledge the VMTK/EvoLib medial-curve behavior and Bouix-Siddiqi-Tannenbaum flux-driven centerline extraction reference.

5. Assumptions

- Backend name is `flux`.
- Valid input values are exactly `{0, 1}`; `{0, 255}` and other non-binary values are rejected.
- Default parameters follow the VMTK public wrapper: threshold `0.0`, sigma `0.5`.
- `--flux-sigma-unit physical` is the default, with `voxels` available for direct voxel-space smoothing.

6. Tests run

- `python -m py_compile skelhub/algorithms/flux/config.py skelhub/algorithms/flux/medial_curve.py skelhub/algorithms/flux/backend.py skelhub/algorithms/flux/__init__.py skelhub/algorithms/__init__.py skelhub/cli/main.py`
- `python -m pytest tests/test_flux_backend.py -q`
- `python -m pytest tests/test_flux_backend.py tests/test_framework_cli.py -q`

7. Remaining risks or recommended next steps

- Compare outputs visually against representative VMTK medial-curve outputs when reference binary-image cases are available.

## 2026-05-13 AEST

### Palagyi-Kuba backend

1. Summary of what changed

- Added the Python-native Palagyi-Kuba 12-subiteration thinning backend, registered as `palagyi_kuba`.
- Added curve and surface modes, PK-specific CLI flags, explicit template inventories, direction scheduling, topology guards, and standard `SkeletonResult` metadata.
- Updated README and algorithm documentation with usage and parameter notes.

2. Files added, removed, or modified

- Added `skelhub/algorithms/palagyi_kuba/`.
- Added `tests/test_palagyi_kuba_backend.py`.
- Modified `skelhub/algorithms/__init__.py`, `skelhub/cli/main.py`, `README.md`, `docs/algorithms.md`, and `docs/LOG.md`.

3. Architecture decisions made

- Kept all PK-specific template, direction, endpoint, and thinning code inside `skelhub.algorithms.palagyi_kuba`.
- Used SkelHub's standard NIfTI run path and returned only a binary same-shape skeleton volume; no graph output is produced by this backend.
- Recorded the implementation's signed axis convention and source template filenames in backend metadata for traceability.

4. Assumptions

- None left open from the implementation plan: curve and surface modes are both exposed; non-binary input is thresholded at `0.5` by default; axis and sign conventions follow the user-approved mapping.

5. Tests run

- `python -m py_compile skelhub/algorithms/palagyi_kuba/config.py skelhub/algorithms/palagyi_kuba/directions.py skelhub/algorithms/palagyi_kuba/templates.py skelhub/algorithms/palagyi_kuba/thinning.py skelhub/algorithms/palagyi_kuba/backend.py skelhub/algorithms/palagyi_kuba/__init__.py skelhub/algorithms/__init__.py skelhub/cli/main.py`
- `python -m pytest tests/test_palagyi_kuba_backend.py -q`
- `python -m pytest tests/test_palagyi_kuba_backend.py tests/test_framework_cli.py -q`

6. Remaining risks or recommended next steps

- Visually compare curve and surface outputs against known Palagyi-Kuba reference outputs when small reference volumes are available.

### L1 v2 refinements

1. Summary of what changed

- Implemented the v2 L1-medial skeleton refinement path inside `skelhub.algorithms.l1_skeleton`.
- Added inverse local-density weighting during attraction, branch-curve extraction from high-confidence contracted samples, endpoint merging, final branch smoothing/segmentation, and branch-local ellipse re-centering based on the `ALGORITHM.md` additional note.
- Added `--l1-output-mode {branches,points}` so the default output rasterizes final branch curves while the earlier contracted-point output remains available for comparison.
- Added CLI/config toggles for density weighting and ellipse re-centering.

2. Files added, removed, or modified

- Modified `skelhub/algorithms/l1_skeleton/config.py`, `skeleton.py`, `rasterize.py`, and `backend.py`.
- Modified `skelhub/cli/main.py`.
- Modified `tests/test_l1_skeleton_backend.py`.
- Modified `README.md`, `docs/algorithms.md`, `docs/architecture.md`, and `docs/LOG.md`.

3. Architecture decisions made

- Kept the implementation Python-native rather than copying C++ source because the local L1-Skeleton reference still has unclear license coverage and UI-heavy C++ dependencies.
- Treated branches as L1-internal data, not framework graphs; the backend still returns a standard binary `SkeletonResult.skeleton` and leaves `SkeletonResult.graph` unset.
- Used `/scratch/user/uqmxu4/Tools/Skel_Refs/L1-Skeleton/ALGORITHM.md` as the authority for ellipse re-centering because the C++ tree exposes only a `Need Recentering` parameter, not a concrete implementation path.

4. Assumptions

- Foreground voxels remain `data > 0`; outputs remain binary `{0, 1}` `uint8`.
- Branch mode is the v2 default. Point mode exists for regression and visual comparison with the earlier contraction-only behavior.
- The ellipse re-centering fit is skipped when a branch node has too few cross-section points, with attempted/applied counts recorded in metadata.

5. Tests run

- `python -m py_compile skelhub/algorithms/l1_skeleton/config.py skelhub/algorithms/l1_skeleton/skeleton.py skelhub/algorithms/l1_skeleton/rasterize.py skelhub/algorithms/l1_skeleton/backend.py skelhub/cli/main.py`
- `python -m pytest tests/test_l1_skeleton_backend.py -q`
- `python -m pytest tests/test_framework_cli.py -q`

6. Remaining risks or recommended next steps

- Compare v2 branch outputs against representative real L1-Skeleton reference cases when a runnable/reference output is available.
- Tune branch-search thresholds for highly anisotropic or sparse foreground volumes if visual inspection shows over-merged or under-segmented branches.

1. Summary of what changed

- Added the Python-native L1-medial skeleton backend, registered as `l1_skeleton`.
- Implemented foreground voxel to point-cloud sampling, KDTree-based L1 attraction and conditional repulsion, PCA directionality scoring, and point rasterization.
- Added CLI flags for L1 sampling, radius scheduling, convergence, repulsion, and deterministic seeding.
- Documented provenance and license status for the local L1-Skeleton C++ reference repository.

2. Files added, removed, or modified

- Added `skelhub/algorithms/l1_skeleton/`.
- Added `tests/test_l1_skeleton_backend.py`.
- Modified `.gitignore`, `skelhub/algorithms/__init__.py`, `skelhub/cli/main.py`, `README.md`, `docs/algorithms.md`, `docs/architecture.md`, and `docs/LOG.md`.

3. Architecture decisions made

- Implemented a Python-native backend instead of binding the C++/Qt reference code because the original repo does not include a clear license file and has heavyweight UI/build dependencies.
- Kept L1-specific point-cloud contraction and rasterization isolated inside `skelhub.algorithms.l1_skeleton`.
- Removed the earlier sparse graph builder and optional GraphML output because that processing path was not part of the original L1-Skeleton codebase.
- Returned a standard binary `SkeletonResult.skeleton`; `SkeletonResult.graph` is left unset for this backend.

4. Assumptions

- Foreground voxels are `data > 0`; outputs are binary `{0, 1}` `uint8`.
- Density weighting, ellipse re-centering, and the original branch-search/final-segmentation machinery are deferred refinements.
- Spacing is used as a simple per-axis scale for point coordinates when available.

## 2026-05-08 AEST

1. Summary of what changed

- Extended `skelhub graphviz` so the PyVista viewer can load both GraphML files and binary NIfTI volumes in the same session.
- Added NIfTI validation that accepts exactly binary `{0, 1}` values, renders foreground voxels as unit blocks, and rejects non-binary volumes with a warning.
- Added mixed-format import/drop handling, type labels in the top-left file list, and slider visibility rules that hide graph appearance sliders for active NIfTI files while keeping command buttons available.
- Updated README and CLI help text for GraphML/NIfTI viewer support.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `skelhub/visualization/__init__.py`.
- Modified `skelhub/cli/main.py`.
- Modified `skelhub/api.py`.
- Modified `tests/test_graph_visualization.py`.
- Modified `README.md` and `docs/LOG.md`.

3. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/visualization/__init__.py skelhub/cli/main.py tests/test_graph_visualization.py`
- `python -m pytest tests/test_graph_visualization.py -q`
- `python -m pytest tests/test_framework_cli.py::test_framework_graphviz_cli_reports_missing_coordinates -q`
- `python -m skelhub graphviz --help`

## 2026-05-07 18:34:15 AEST

1. Summary of what changed

- Added the VascGraph Laplacian graph-contraction skeletonization path as SkelHub's third backend, registered as `laplacian`.
- Ported the required graph generation, contraction, refinement, node cleaning, 26-connected rasterization, and cleaned GraphML export into `skelhub.algorithms.laplacian`.
- Added CLI support for `--graph_output`, `--graph_original`, and the Laplacian parameters from `VascularGraph/demo_skeleton.py`.
- Updated README and algorithm/architecture docs for the new backend.

2. Files added, removed, or modified

- Added `skelhub/algorithms/laplacian/`.
- Added `tests/test_laplacian_backend.py`.
- Modified `.gitignore` to allow the new Laplacian test file to be tracked.
- Modified `skelhub/algorithms/__init__.py`.
- Modified `skelhub/cli/main.py`.
- Modified `pyproject.toml` and `requirements.txt` to declare NetworkX as a direct dependency.
- Modified `README.md`, `docs/algorithms.md`, `docs/architecture.md`, and `docs/LOG.md`.

3. Architecture decisions made

- Kept the backend self-contained instead of importing VascularGraph at runtime, because the original code relies on old NetworkX APIs.
- Preserved the graph-native algorithm internally while returning SkelHub's standard rasterized skeleton NIfTI output.
- Wrote optional GraphML from the cleaned graph with world-coordinate `X`, `Y`, `Z` fields and explicit voxel-position metadata.
- Added optional GraphML export for the refined graph before `post_node_cleaning()`.

4. Assumptions

- The backend name is `laplacian`.
- Demo defaults from `VascularGraph/demo_skeleton.py` are the public SkelHub defaults.
- Rasterized graph edges should be binary and 26-connected within the source volume shape.

5. Tests run

- `python -m py_compile skelhub/algorithms/laplacian/*.py skelhub/algorithms/__init__.py skelhub/cli/main.py`
- `python -m pytest tests/test_laplacian_backend.py -q`
- `python -m pytest tests/test_laplacian_backend.py tests/test_framework_cli.py tests/test_lee94_backend.py tests/test_graphgen.py -q`
- `python -m pytest tests/test_laplacian_backend.py tests/test_framework_cli.py -q`
- `python -m pytest -q` completed with 92 passed and 2 unrelated failures: `tests/test_evaluation_metrics.py::test_endpoint_count_uses_6_connectivity_for_diagonal_tip_cases` and `tests/test_graph_visualization.py::test_slider_setup_uses_separated_right_aligned_compact_positions`.
- `python -m py_compile skelhub/algorithms/laplacian/config.py skelhub/algorithms/laplacian/skeleton.py skelhub/algorithms/laplacian/backend.py skelhub/cli/main.py`
- `python -m skelhub run --algorithm laplacian --input /tmp/skelhub_laplacian_graph_original/input.nii.gz --output /tmp/skelhub_laplacian_graph_original/output.nii.gz --graph_output /tmp/skelhub_laplacian_graph_original/clean.graphml --graph_original /tmp/skelhub_laplacian_graph_original/original.graphml --verbose`
- `python -m skelhub run --algorithm laplacian --input /tmp/skelhub_laplacian_graph_original/input.nii.gz --output /tmp/skelhub_laplacian_graph_original/output_no_graph_original.nii.gz --verbose`

## 2026-05-05 18:10:21 AEST

1. Summary of what changed

- Moved the graph viewer's node-size and edge-thickness sliders farther left while keeping them compact and away from the window boundary.
- Replaced text-background-only command buttons with fixed-size rectangle-backed overlay buttons so the button backgrounds cover their glyphs.
- Replaced the previous `Reset View` behavior with saved initial-camera-state restoration for the active loaded graph.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `tests/test_graph_visualization.py`.
- Modified `README.md`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Added a small `CameraState` model and store the initial camera state on each loaded GraphML entry after its first default render.
- Kept `Reset View` separate from `Refresh`; it restores camera state only and does not rebuild meshes or apply preview slider values.
- Used VTK 2D rectangle actors behind command labels, with a fallback text-background path if the rectangle actor imports are unavailable.

4. Assumptions

- `Reset View` should restore the graph's initial default orientation/framing, not just call `plotter.reset_camera()` from the current orientation.
- Slider span `0.66` to `0.86` provides a clearer left shift while keeping a visible right-side margin.
- Fixed button backgrounds should cover text and icon glyphs with padding.

5. Limitations

- Button rectangles are custom VTK/PyVista overlay actors rather than native GUI controls.
- Camera-state capture depends on the PyVista/VTK camera exposing standard position, focal point, view-up, clipping range, and parallel-scale accessors.
- Live desktop review is still needed to confirm exact glyph centering and rectangle layering across display scaling settings.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/visualization/__init__.py skelhub/cli/main.py tests/test_graph_visualization.py`
- `python -m pytest tests/test_graph_visualization.py -q`

7. Remaining risks or recommended next steps

- Manually run `python -m skelhub graphviz` and verify the slider position, button background coverage, and Reset View after rotating/zooming the camera.

## 2026-05-05 17:52:46 AEST

1. Summary of what changed

- Adjusted the pure-PyVista `skelhub graphviz` overlay layout based on the latest screenshot review.
- Increased vertical separation between the node-size and edge-thickness sliders and kept the compact slider cluster right-aligned with a visible window margin.
- Moved the command controls into an evenly spaced, same-height, bottom-right aligned row.
- Added a blue `Reset View` button next to the red `Refresh` button; it resets camera framing without changing loaded files, meshes, or slider values.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `tests/test_graph_visualization.py`.
- Modified `README.md`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Kept the controls as pure PyVista/VTK overlay text actors with explicit hitboxes and did not add a native GUI layer.
- Added a small `reset_active_view(...)` helper so camera reset is separate from graph rebuilding and refresh-driven appearance changes.
- Computed command button positions from the current plotter window width so the row stays right-aligned with a fixed margin.

4. Assumptions

- `Reset View` means `plotter.reset_camera()` plus render, not resetting files, style values, or graph contents.
- The command row should sit near the bottom-right with a fixed margin from the window edges.
- Wider slider vertical spacing is preferred over keeping the two sliders tightly grouped.

5. Limitations

- The command buttons are still text-actor overlays rather than native widgets, so exact visual dimensions need desktop review.
- Slider placement uses normalized PyVista viewport coordinates; the layout should be checked on both normal and maximized window sizes.
- The local automated checks do not manually exercise the live desktop window.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/visualization/__init__.py skelhub/cli/main.py tests/test_graph_visualization.py`
- `python -m pytest tests/test_graph_visualization.py -q`

7. Remaining risks or recommended next steps

- Manually run `python -m skelhub graphviz` in a desktop-capable environment and review slider overlap, bottom-right row spacing, and Reset View behavior after rotating/zooming the camera.

## 2026-05-05 17:29:31 AEST

1. Summary of what changed

- Polished the pure-PyVista `skelhub graphviz` overlay based on the desktop screenshot review.
- Replaced the large top-left status text with a compact opaque file label that unfolds into a loaded-file list on hover.
- Replaced checkbox-style command controls with custom opaque hitbox buttons for `Import`, `Close`, `<`, `>`, and a red `Refresh`.
- Restyled the node-size and edge-thickness sliders into a smaller upper-right cluster using silver/steel PyVista slider styling.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `tests/test_graph_visualization.py`.
- Modified `README.md`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Kept the viewer pure PyVista and implemented the file list and buttons as overlay text actors with explicit hitboxes and VTK mouse observers.
- Retained the existing session model and graph rendering behavior; the change is limited to overlay controls and event dispatch.
- Kept refresh-based slider application so large graphs are not rebuilt on every slider drag event.

4. Assumptions

- Hovering the top-left file label is the intended trigger for showing the loaded-file list.
- Clicking a filename in the unfolded list should switch the active graph immediately.
- Silver/steel compact 2D sliders are an acceptable approximation of the requested metallic style in pure PyVista.

5. Limitations

- The file list and buttons are custom PyVista/VTK overlays, not native GUI widgets.
- PyVista's 2D slider widget does not support true metallic sphere materials, so the implementation uses metallic-looking colors and compact styling.
- The local automated checks do not manually exercise live hover/click behavior in a desktop window.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/visualization/__init__.py skelhub/cli/main.py tests/test_graph_visualization.py`
- `python -m pytest tests/test_graph_visualization.py -q`
- `python -m pytest tests/test_graph_visualization.py tests/test_framework_cli.py::test_framework_graphviz_cli_reports_missing_coordinates -q`
- `python -m skelhub graphviz --help`

7. Remaining risks or recommended next steps

- Manually run `python -m skelhub graphviz` in a desktop-capable environment and review top-left hover behavior, filename click accuracy, command-button sizing, and slider readability.
- If text-actor button backgrounds still feel too text-shaped on the target desktop, consider adding thin rectangle actors behind the text while keeping the same hitbox dispatch.

## 2026-05-05 15:23:26 AEST

1. Summary of what changed

- Added pure-PyVista session controls to `skelhub graphviz` so one viewer can load multiple GraphML files while displaying one active graph at a time.
- Added in-canvas `Import`, `Close`, `Prev`, `Next`, and `Refresh` controls, plus node-size and edge-thickness sliders whose preview values apply on refresh.
- Added best-effort `.graphml` drag-and-drop handling through VTK drop-file events when the active render-window backend supports them.
- Kept the existing CLI/API contract for empty launches, initial `--input`, `--node_size`, and `--edge_thickness`.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `skelhub/visualization/__init__.py`.
- Modified `tests/test_graph_visualization.py`.
- Modified `README.md`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Kept the viewer on pure PyVista instead of adding a Qt application shell, so controls are VTK/PyVista overlays rather than native menus or dock widgets.
- Added a local `GraphViewerSession` state model for loaded files, active file selection, preview slider values, committed appearance options, and current graph actors.
- Rebuilds active graph actors only when switching files, closing files, importing files, dropping files, or pressing `Refresh`; slider movement alone updates preview state.
- Used a small Tk file dialog for local import because pure PyVista does not provide a native file picker.

4. Assumptions

- Re-loading the same GraphML path should reactivate the existing session entry instead of adding a duplicate.
- Dropping several valid GraphML files should load them all and activate the first valid file in the dropped batch.
- Slider ranges of `0.5` to `40.0` for node size and `0.1` to `10.0` for edge thickness are practical defaults for this pure-PyVista viewer.

5. Limitations

- There is no native `File` dropdown, native `Tool` tab, docked sidebar, or separate adjacent tool window in this implementation.
- The in-canvas controls are simple PyVista/VTK widgets, so their final look and placement must be reviewed in a desktop session.
- Drag-and-drop depends on whether the active VTK/PyVista desktop backend emits `DropFilesEvent` with file paths.
- The local automated checks do not manually exercise the interactive desktop window.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/visualization/__init__.py skelhub/cli/main.py tests/test_graph_visualization.py`
- `python -m pytest tests/test_graph_visualization.py -q`
- `python -m pytest tests/test_graph_visualization.py tests/test_framework_cli.py::test_framework_graphviz_cli_reports_missing_coordinates -q`
- `python -m skelhub graphviz --help`

7. Remaining risks or recommended next steps

- Manually run `python -m skelhub graphviz` in a desktop-capable environment and review the in-canvas controls, file dialog, drag-and-drop behavior, and refresh-time performance on representative GraphML files.
- If drag-and-drop does not fire on the target desktop backend, keep `Import` as the supported local-file path and revisit a Qt shell only if native drop behavior becomes essential.

## 2026-04-29 15:51:59 AEST

1. Summary of what changed

- Rewrote `skelhub graphviz` from the old PySide6/Qt3D implementation to a lightweight PyVista-based GraphML viewer.
- Kept the public `skelhub graphviz` command and `launch_graph_viewer(...)` API, including the optional empty-viewer launch when `--input` is omitted.
- Reduced the viewer scope to loading GraphML node coordinates and rendering constant-size nodes and edges; removed the old multi-file session, toolbar, rebuild, diagnostics, and appearance-panel behavior.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `skelhub/visualization/__init__.py`.
- Modified `skelhub/cli/main.py`.
- Modified `pyproject.toml`.
- Modified `requirements.txt`.
- Modified `README.md`.
- Modified `docs/architecture.md`.
- Modified `.gitignore` to keep most test artifacts ignored while allowing `tests/test_graph_visualization.py` to be tracked.
- Added `tests/test_graph_visualization.py`.
- Modified `docs/LOG.md`.

3. Architecture decisions made

- Split visualization responsibilities into GraphML I/O/validation and PyVista scene construction within the visualization module.
- Used `igraph` for GraphML loading and PyVista for rendering, with `pyvista>=0.47,<0.48` as the only new direct visualization dependency.
- Removed direct `PySide6` and `matplotlib` dependencies from SkelHub config; PyVista brings its own render stack transitively.
- Implemented the viewer independently from VesselVio code so the change uses only the general idea of PyVista graph rendering and does not copy GPL-covered implementation details.

4. Assumptions

- SkelHub GraphML node coordinates are supplied as `X`, `Y`, `Z`, with lowercase `x`, `y`, `z` accepted as a small compatibility convenience.
- Radius, length, tortuosity, annotations, movies, file menus, multi-file sessions, and live appearance controls remain out of scope for this first PyVista rewrite.
- `docs/LOG.md` is the project log to update; no root `LOG.md` was created.

5. Limitations

- The local session is headless, so the interactive desktop window was not manually exercised.
- The PyVista offscreen smoke test emits a VTK warning about the missing `DISPLAY`, but still builds and closes the plotter successfully.
- `python -m pytest -q` still has one unrelated evaluation failure in `tests/test_evaluation_metrics.py::test_endpoint_count_uses_6_connectivity_for_diagonal_tip_cases`.

6. Tests run

- `python -m pip install --dry-run 'pyvista>=0.47,<0.48'`
- `python -m pip install 'pyvista>=0.47,<0.48'`
- `python -c "import pyvista, vtk, igraph, numpy; print('imports ok', pyvista.__version__, vtk.vtkVersion.GetVTKVersion())"`
- Direct PyVista offscreen smoke script creating a tiny graph plotter with `build_graph_plotter(..., off_screen=True)`.
- `python -m skelhub graphviz --help`
- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/visualization/__init__.py skelhub/cli/main.py tests/test_graph_visualization.py`
- `python -m pytest tests/test_graph_visualization.py tests/test_framework_cli.py::test_framework_graphviz_cli_reports_missing_coordinates -q` passed with 14 tests.
- `python -m pytest -q` completed with 67 passed and 1 unrelated evaluation failure.

7. Remaining risks or recommended next steps

- Run `python -m skelhub graphviz --input ./test_data/simple_graph/sample.graphml` in a desktop-capable environment to confirm the interactive PyVista window behavior.
- Decide separately whether more of `/tests/` should be tracked; this change only unignores the visualization test file needed for the PyVista rewrite.

## 2026-04-29 12:47:02 AEST

1. Summary of what changed

- Added a Voreen-faithful skeleton-to-protograph GraphML generation path under `skelhub/postprocessing/graphgen/`.
- Implemented the `NeighborCountVoxelClassifier -> connected components -> ProtoGraph` path for 3D skeleton volumes, including 26-neighborhood classification, end/regular/branch grouping, synthetic support nodes for freestanding regular loops, direct node-to-node empty edges, and GraphML export.
- Added the unified CLI command `skelhub graphgen -i INPUT -o OUTPUT` and a public API wrapper for generating GraphML from a skeleton NIfTI.

2. Files added, removed, or modified

- Added `skelhub/postprocessing/graphgen/classification.py`.
- Added `skelhub/postprocessing/graphgen/components.py`.
- Added `skelhub/postprocessing/graphgen/protograph.py`.
- Added `skelhub/postprocessing/graphgen/graphml.py`.
- Added `skelhub/postprocessing/graphgen/api.py`.
- Added `skelhub/postprocessing/graphgen/__init__.py`.
- Added `tests/test_graphgen.py`.
- Modified `skelhub/postprocessing/__init__.py`.
- Modified `skelhub/api.py`.
- Modified `skelhub/__init__.py`.
- Modified `skelhub/cli/main.py`.
- Modified `LOG.md`.

3. Architecture decisions made

- Placed graph generation in `skelhub/postprocessing/graphgen/` because graphification is a postprocessing stage and should stay separate from algorithm backends and evaluation.
- Left `skelhub/evaluation/graph_generation.py` and `skelhub/evaluation/skel_to_graph.py` untouched because they are legacy/test scripts and are not wired into the new CLI/API path.
- Used a modular Python implementation so classification, component extraction, proto-graph construction, GraphML export, and orchestration can be maintained independently.
- Exported viewer-compatible GraphML node coordinates as `X`, `Y`, and `Z`, with JSON-encoded voxel support and centerline attributes for traceability.

4. Assumptions

- "100% preserved original functionality" means preserving Voreen's skeleton-to-protograph behavior, not the later segmentation-supported `VesselGraph` feature extraction.
- NIfTI nonzero voxels are treated as skeleton foreground.
- The new graphgen path is a postprocessing API/CLI only; evaluation will not call it yet.
- The GraphML output represents proto-graph topology and geometry, not radius, volume, roundness, or other segmentation-derived vessel features.

5. Limitations

- The Python component extraction preserves Voreen's class semantics and proto-graph topology behavior, but it reconstructs connected components with Python/scipy arrays rather than copying Voreen's row-run storage implementation byte-for-byte.
- Edge centerlines are ordered from 26-neighbor adjacency; equivalent topology is the goal, not matching Voreen's temporary run-tree storage order in every tie case.
- The local user-level `pytest` installation still fails during import with `AttributeError: __spec__`, and the repository `.venv` still does not have `pytest` installed.

6. Tests run

- `python -m py_compile skelhub/postprocessing/graphgen/classification.py skelhub/postprocessing/graphgen/components.py skelhub/postprocessing/graphgen/protograph.py skelhub/postprocessing/graphgen/graphml.py skelhub/postprocessing/graphgen/api.py skelhub/postprocessing/__init__.py skelhub/cli/main.py skelhub/api.py skelhub/__init__.py tests/test_graphgen.py`
- Direct Python smoke assertions covering classification, straight-chain graph generation, branch graph generation, synthetic-loop support, and GraphML export/loading.
- `python -m skelhub graphgen -i test_data/lsys_gt/iter_4_8_step_1/Lnet_i4_0_tort_centreline_26conn.nii.gz -o /tmp/skelhub_graphgen_*/lsys.graphml --verbose`, followed by `igraph` loading and non-empty node/edge assertions. The generated graph loaded with 4 nodes and 3 edges.
- `python -m skelhub graphgen --help`
- `python -m skelhub graphviz --help`
- Attempted `python -m pytest tests/test_graphgen.py -q`; blocked by the user-level pytest import error.
- Attempted `.venv/bin/python -m pytest tests/test_graphgen.py -q`; blocked because pytest is not installed in `.venv`.
- Attempted `python -m pytest tests/test_framework_cli.py tests/test_graph_visualization.py -q`; blocked by the same user-level pytest import error.

7. Remaining risks or recommended next steps

- Run `python -m pytest tests/test_graphgen.py tests/test_framework_cli.py tests/test_graph_visualization.py -q` in an environment with a working pytest installation.
- Compare a few small synthetic skeletons against Voreen output directly if exact edge ordering, not just equivalent topology, becomes important.

## 2026-04-29 00:33:15 AEST

1. Summary of what changed

- Fixed the graph viewer appearance panel not showing when the `Appearance` toolbar button was toggled.
- Moved the controls from a QWidget overlay on top of the Qt3D window container into a right-side `QDockWidget`, which avoids native-window stacking issues from `QWidget.createWindowContainer`.
- Kept the existing node size, edge thickness, and panel opacity slider behavior unchanged.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `README.md`.
- Modified `LOG.md`.

3. Architecture decisions made

- Kept the fix local to the visualization window layout and did not change graph loading, scene construction, CLI/API behavior, or algorithm/evaluation code.
- Used Qt's main-window dock system instead of sibling-widget overlay stacking because the Qt3D canvas is hosted as a native child window.
- Kept the right-side toolbar toggle as the single control for showing and hiding the panel.

4. Assumptions

- A right-side dock panel is acceptable for the same tool-panel workflow because it is visible and stable across Qt platforms.
- The current default panel opacity is `0.5`, and the opacity slider now starts at that same value.

5. Limitations

- The panel is beside the canvas rather than painted over the canvas, avoiding the bug but slightly changing the visual placement from the original sketch.
- This environment still cannot manually exercise the live PySide6 desktop window.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/cli/main.py skelhub/api.py`
- `python -m skelhub graphviz --help`

7. Remaining risks or recommended next steps

- Manually launch `python -m skelhub graphviz --input <graph.graphml>` in the target desktop session to confirm the dock appears immediately and toggles correctly.

## 2026-04-29 00:20:23 AEST

1. Summary of what changed

- Added a toolbar-toggled appearance panel to the `skelhub graphviz` viewer, matching the requested upper-right canvas control layout.
- Added real-time sliders for node size, edge thickness, and panel opacity.
- Mapped the edge thickness slider to the effective rendered Qt line-width range, now `2.0` to `10.0`, and kept slider values bounded to the supported intervals.
- Removed the unused `_edge_radius` scene metric path so edge sizing has one active implementation path.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `tests/test_graph_visualization.py`.
- Modified `README.md`.
- Modified `LOG.md`.

3. Architecture decisions made

- Kept the change isolated to the visualization layer; CLI parsing, graph loading, algorithms, evaluation, and framework API behavior are unchanged.
- Reused the existing scene rebuild path for live appearance updates instead of adding a separate renderer mutation path.
- Suppressed repeated diagnostic prints during slider-driven rebuilds so interactive updates do not flood the terminal.

4. Assumptions

- The node size slider uses a practical viewer-control interval of `0.5` to `40.0` because node size previously had only a positive-value validation and no renderer upper bound.
- The edge thickness slider uses the backend's effective rendered line-width interval, mapping `edge_thickness * 1.6` onto `2.0` to `10.0`.
- The appearance panel starts visible and can be hidden from the right side of the toolbar with the `Appearance` toggle.

5. Limitations

- The panel rebuilds the active graph scene while sliders move; very large graphs may feel less smooth than a renderer with mutable per-entity style state.
- The local environment could compile and smoke-check the viewer logic, but it was not possible to manually exercise the live PySide6 window in this session.
- The user-level `pytest` installation fails during import with `AttributeError: __spec__`, and the repository `.venv` does not have `pytest` installed.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py tests/test_graph_visualization.py skelhub/cli/main.py skelhub/api.py`
- `.venv/bin/python -m py_compile skelhub/visualization/graph_viewer.py tests/test_graph_visualization.py skelhub/cli/main.py skelhub/api.py`
- Direct Python smoke script checking edge thickness range mapping and scene metric construction.
- Attempted `python -m pytest tests/test_graph_visualization.py -q`; blocked by the user-level pytest import error.
- Attempted `.venv/bin/python -m pytest tests/test_graph_visualization.py -q`; blocked because pytest is not installed in `.venv`.

7. Remaining risks or recommended next steps

- Manually launch `python -m skelhub graphviz --input <graph.graphml>` in a desktop PySide6 environment to confirm the overlay stacking works above `QWidget.createWindowContainer` on the target platform.
- If the live rebuild path is too slow on large vessel graphs, add a short Qt debounce timer or migrate edge/node styling to mutable render-state objects.

## 2026-04-20 22:00:36 AEST

1. Summary of what changed

- Replaced the evaluation placeholder with the first working voxel-based evaluation subsystem under `skelhub/evaluation/` for paired binary 3D predicted/reference skeleton volumes.
- Implemented geometry preservation with the buffer method, 3D morphology quality metrics, normalized quality variants, and the global performance score `P`.
- Extended the unified CLI and framework API so `skelhub evaluate` now requires prediction, reference, and buffer-radius inputs, always prints a report, and can optionally emit structured JSON output.

2. Files added, removed, or modified

- Added `skelhub/evaluation/evaluator.py`.
- Added `skelhub/evaluation/geometry.py`.
- Added `skelhub/evaluation/morphology.py`.
- Added `skelhub/evaluation/reporting.py`.
- Added `skelhub/evaluation/validation.py`.
- Modified `skelhub/core/models.py`.
- Modified `skelhub/evaluation/__init__.py`.
- Removed `skelhub/evaluation/placeholder.py`.
- Modified `skelhub/api.py`.
- Modified `skelhub/cli/main.py`.
- Added `tests/test_evaluation_metrics.py`.
- Removed `tests/test_evaluation_placeholder.py`.
- Modified `tests/__init__.py`.
- Modified `README.md`.
- Modified `docs/evaluation.md`.
- Modified `docs/architecture.md`.
- Modified `LOG.md`.

3. Architecture decisions made

- Kept the v1 evaluator purely voxel-based and algorithm-agnostic, with no dependency on MCP internals and no coupling to `graph_generation.py` or `skel_to_graph.py`.
- Split evaluation responsibilities into validation, geometry, morphology, reporting, and orchestration modules so future extensions can add metrics or `SkeletonResult` wrappers without rewriting the core array-level evaluator.
- Extended the shared framework-level `EvaluationResult` instead of inventing a separate result container, while keeping the new fields explicit enough for terminal and JSON reporting.

4. Assumptions

- The v1 morphology metrics should use signed differences relative to reference counts when those counts are non-zero, with explicit fallback behavior and warnings when a reference count is zero.
- Zero-denominator geometry cases should resolve to `1.0` only when both skeletons are empty; otherwise they should resolve to `0.0` with a warning so the behavior stays explicit and stable.
- Physical buffer radii in micrometers should only be accepted when the underlying image spacing units are convertible from the NIfTI header.

5. Limitations

- The evaluator is 3D only and expects raw binary skeleton inputs; it does not resample, threshold, or repair invalid data automatically.
- The implementation is voxel-based only and does not yet compute graph-based metrics or consume `SkeletonResult` objects as the main public input path.
- Physical micrometer radii depend on usable NIfTI spatial units; files with unknown spatial units will fail clearly for `--buffer-radius-unit um`.

6. Tests run

- `python -m pytest /scratch/user/uqmxu4/Tools/SkelHub/tests/test_evaluation_metrics.py -q`
- `python -m pytest /scratch/user/uqmxu4/Tools/SkelHub/tests/test_framework_core.py /scratch/user/uqmxu4/Tools/SkelHub/tests/test_framework_cli.py -q`

7. Remaining risks or recommended next steps

- Add a thin `SkeletonResult`-aware wrapper so framework-produced skeleton outputs can flow into the same evaluator without going back to disk first.
- Consider whether future revisions should expose more formal metric sub-objects inside `EvaluationResult` once the metric set grows beyond the current v1 surface.
- Manually exercise `skelhub evaluate` on representative real NIfTI skeleton pairs, especially anisotropic datasets and micrometer-radius runs, to confirm the warning and reporting ergonomics feel right.

## 2026-04-15 00:00:02 AEST

1. Summary of what changed

- Updated `skelhub graphviz` so `--input` is now optional: the viewer can start either with an initial GraphML file loaded or in an empty state.
- Kept the existing toolbar-based file-management workflow and connected the empty-start path to the same session model used for later interactive loads.
- Added focused non-GUI tests covering both empty viewer launch and CLI help output for the optional input form.

2. Files added, removed, or modified

- Modified `skelhub/cli/main.py`.
- Modified `skelhub/api.py`.
- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `tests/test_graph_visualization.py`.
- Modified `tests/test_framework_cli.py`.
- Modified `README.md`.
- Modified `LOG.md`.

3. Architecture decisions made

- Kept the behavior change limited to the graph viewer CLI path and visualization launch flow; algorithm execution and other CLI commands are unchanged.
- Preserved the separation between CLI argument handling, framework API dispatch, viewer session state, and graph loading/rendering logic.
- Reused the existing empty-scene handling already present in the viewer instead of introducing a new parallel launch path.

4. Assumptions

- Opening an empty viewer window is a valid and useful default when users want to browse for GraphML files interactively after launch.
- Strict validation should remain unchanged once a GraphML path is actually provided, whether through the CLI or the toolbar.

5. Limitations

- This workspace still does not have `PySide6` installed, so the empty-start and initial-file-start flows could only be verified with stubbed non-GUI tests here.
- The CLI now permits `skelhub graphviz` without `--input`, but launching still requires the optional viewer dependencies and a desktop-capable environment.

6. Tests run

- `python -m py_compile /scratch/user/uqmxu4/Tools/SkelHub/skelhub/visualization/graph_viewer.py /scratch/user/uqmxu4/Tools/SkelHub/skelhub/cli/main.py /scratch/user/uqmxu4/Tools/SkelHub/skelhub/api.py /scratch/user/uqmxu4/Tools/SkelHub/tests/test_graph_visualization.py /scratch/user/uqmxu4/Tools/SkelHub/tests/test_framework_cli.py`
- `python -m skelhub graphviz --help`
- Direct Python smoke script stubbing the Qt window layer to confirm `launch_graph_viewer(None)` starts with an empty session and `launch_graph_viewer(path)` starts with one active loaded file.

7. Remaining risks or recommended next steps

- In a desktop-capable environment with `PySide6` installed, manually verify both `python -m skelhub graphviz` and `python -m skelhub graphviz --input ./test_data/simple_graph/sample.graphml` to confirm the empty-state and preloaded-state window behavior feels correct.

## 2026-04-15 00:00:01 AEST

1. Summary of what changed

- Extended the Qt3D graph viewer window into a toolbar-based file-management UI with a `File` menu for loading, unloading, and switching between GraphML files during one viewer session.
- Added explicit viewer-session state tracking for loaded files and the active file while keeping GraphML loading and scene rendering concerns separated.
- Preserved the existing `skelhub graphviz --input ...` flow so the CLI-provided file becomes the initially active entry in the new menu.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `tests/test_graph_visualization.py`.
- Modified `README.md`.
- Modified `LOG.md`.

3. Architecture decisions made

- Kept the change localized to `skelhub.visualization` instead of spreading viewer state into CLI or framework orchestration code.
- Separated responsibilities inside the viewer module into session state, scene switching, and window/menu actions so future viewer actions can extend the same seam without redesigning the subsystem.
- Reused the existing GraphML loading path and scene builder so rendering behavior and graph parsing rules stay unchanged.

4. Assumptions

- Re-loading the same GraphML file in one session should not create duplicate session entries; it should simply reactivate the already loaded file.
- When unloading the current file while others remain loaded, switching to the next remaining entry in load order is a clear default behavior.

5. Limitations

- This workspace still does not have `PySide6` installed, so the new toolbar could not be exercised in a live desktop session here.
- The loaded-file list currently uses menu entries with a checkmark indicator and path-based labels; richer recent-file or rename behavior is intentionally out of scope.

6. Tests run

- `python -m py_compile /scratch/user/uqmxu4/Tools/SkelHub/skelhub/visualization/graph_viewer.py /scratch/user/uqmxu4/Tools/SkelHub/tests/test_graph_visualization.py /scratch/user/uqmxu4/Tools/SkelHub/skelhub/cli/main.py /scratch/user/uqmxu4/Tools/SkelHub/skelhub/api.py`
- Direct Python smoke script importing `skelhub.visualization.graph_viewer`, loading sample GraphML files through `GraphViewerSession`, and verifying duplicate-load, switch, and unload-to-empty-state behavior.
- `python -m skelhub graphviz --help`

7. Remaining risks or recommended next steps

- Run `python -m skelhub graphviz --input ./test_data/simple_graph/sample.graphml` in a desktop-capable environment with `PySide6` available to confirm the toolbar/menu interaction and scene swapping feel right in practice.

## 2026-04-15 00:00:00 AEST

1. Summary of what changed

- Fixed the blank `skelhub graphviz` window regression by reworking the PySide6 Qt3D viewer's scene sizing, camera framing, and material setup.
- Replaced fragile nested Qt binding access with canonical PySide6 Qt3D classes so scene construction is less likely to fail silently.
- Added focused non-GUI tests for scene metrics and sample-graph entity counts to guard against future “window opens but nothing is visible” regressions.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `tests/test_graph_visualization.py`.

3. Architecture decisions made

- Kept the fix localized to the visualization backend without changing CLI or framework API behavior.
- Preserved the current Qt3D rendering model using sphere nodes and cylinder edges instead of broadening scope into a custom renderer rewrite.
- Moved first-launch visibility decisions into explicit scene-metric helpers so the behavior is testable without a live GUI runtime.

4. Assumptions

- The blank viewer was caused by render-scale and camera-framing issues rather than GraphML parsing, because the command already fails clearly when coordinates are missing.
- Ensuring visibility on initial launch is more important than matching the previous `pyqtgraph` viewer's exact apparent sizing.

5. Limitations

- This workspace still does not have `PySide6` installed, so the final interactive desktop launch could not be verified locally here.
- The new tests validate scene math and renderable counts, but they do not provide a pixel-level image assertion of the final Qt3D frame.

6. Tests run

- `python -m py_compile /scratch/user/uqmxu4/Tools/SkelHub/skelhub/visualization/graph_viewer.py /scratch/user/uqmxu4/Tools/SkelHub/tests/test_graph_visualization.py /scratch/user/uqmxu4/Tools/SkelHub/skelhub/cli/main.py /scratch/user/uqmxu4/Tools/SkelHub/skelhub/api.py`
- Direct smoke script confirming `load_graph_visualization_data()` loads `test_data/simple_graph/sample.graphml`, `_scene_entity_counts()` returns `(3, 3)`, and `_compute_scene_metrics()` now yields visibly sized radii and a bounded camera distance.
- `python -m skelhub graphviz --help`

7. Remaining risks or recommended next steps

- Install `PySide6` in a desktop-capable environment and manually run `python -m skelhub graphviz --input ./test_data/simple_graph/sample.graphml` to confirm the graph is visible immediately and the orbit controls feel right.

## 2026-04-14 00:00:04 AEST

1. Summary of what changed

- Migrated `skelhub graphviz` from the previous `pyqtgraph`/`PyQt6`/`PyOpenGL` dependency path to a localized `PySide6` Qt3D implementation.
- Kept the existing GraphML loading path, CLI contract, and appearance flags while replacing the viewer window and scene construction backend.
- Updated packaging, tests, and documentation so the optional graph-visualization extra now installs `PySide6` instead of the previous stack.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `skelhub/cli/main.py`.
- Modified `pyproject.toml`.
- Modified `README.md`.
- Modified `docs/architecture.md`.
- Modified `tests/test_graph_visualization.py`.

3. Architecture decisions made

- Kept CLI and framework orchestration thin: `skelhub.cli` and `skelhub.api` still dispatch into `skelhub.visualization` without introducing a new cross-cutting abstraction.
- Preserved lazy optional GUI imports so base package installs and non-graph CLI paths remain unaffected.
- Used a minimal Qt3D scene graph with shared sphere and cylinder meshes to keep the migration focused on backend replacement rather than a broader visualization redesign.

4. Assumptions

- A `PySide6`-only optional dependency is acceptable for the graph viewer feature and is preferred over retaining mixed Qt bindings or `pyqtgraph`.
- The intended GraphML inputs continue to provide explicit 3D node coordinates through `X`, `Y`, `Z` or existing compatibility fallbacks.

5. Limitations

- The new viewer renders node and edge thickness in scene-space Qt3D geometry rather than the old pixel-space `pyqtgraph` primitives, so apparent sizing can vary somewhat with graph scale and camera distance.
- Large graphs may render more slowly than the previous OpenGL line/scatter path because the minimal migration uses Qt3D entities for spheres and cylinders instead of a custom batched renderer.
- This workspace does not currently have `PySide6` installed, so the successful optional-dependency import path could only be covered by a skipped test rather than an executed local runtime check.

6. Tests run

- `python -m py_compile /scratch/user/uqmxu4/Tools/SkelHub/skelhub/visualization/graph_viewer.py /scratch/user/uqmxu4/Tools/SkelHub/skelhub/cli/main.py /scratch/user/uqmxu4/Tools/SkelHub/skelhub/api.py /scratch/user/uqmxu4/Tools/SkelHub/tests/test_graph_visualization.py /scratch/user/uqmxu4/Tools/SkelHub/tests/test_framework_cli.py`
- `python -m skelhub graphviz --help`
- Direct smoke script confirming `load_graph_visualization_data()` still loads a minimal GraphML file with `X/Y/Z` coordinates and returns the expected node and edge arrays.
- Direct smoke script confirming `python -m skelhub graphviz --input <missing-coordinates.graphml>` exits with code `2` and emits the expected missing-coordinate error.
- Direct smoke script confirming the missing-optional-dependency error now points to `PySide6` and the `.[graphviz]` install extra.
- Attempted `python -m pytest tests/test_graph_visualization.py tests/test_framework_cli.py`, but the environment still fails before collection with the pre-existing `AttributeError: __spec__` issue in the installed `py`/`pytest` stack.

7. Remaining risks or recommended next steps

- Install the optional extra with `python -m pip install -e .[graphviz]` in a desktop-capable environment and manually open a representative GraphML file to validate the interaction feel and default camera framing.
- If very large vessel graphs become a performance bottleneck, consider a future batched Qt3D geometry path, but that was intentionally out of scope for this migration.

## 2026-04-14 00:00:03 AEST

1. Summary of what changed

- Refined the `skelhub graphviz` Qt import diagnostics to distinguish between genuinely missing optional packages and Qt runtime ABI/library conflicts.
- Added environment-aware error details including the active interpreter, detected `skelhub` launch path, and a targeted note for `Qt_6_PRIVATE_API` / `libQt6` shared-library mismatch cases.
- Expanded graph viewer troubleshooting guidance in the README to cover same-interpreter installs and conflicting Qt libraries from `LD_LIBRARY_PATH` or environment modules.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `tests/test_graph_visualization.py`.
- Modified `README.md`.

3. Architecture decisions made

- Kept Qt imports lazy and optional, preserving the current packaging model and CLI behavior outside the graph viewer launch path.
- Limited the fix to dependency-loading diagnostics and documentation rather than changing extras, import topology, or mandatory dependencies.

4. Assumptions

- The reported `Qt_6_PRIVATE_API` failure is caused by incompatible Qt shared libraries being loaded at runtime, not by malformed GraphML input.
- The existing optional dependency declaration remains correct and does not need renaming or restructuring.

5. Limitations

- This patch improves diagnosis only; it does not automatically sanitize user shell environments or unload conflicting site Qt modules.
- Successful interactive launch still depends on installing the optional extras into the same interpreter that runs `python -m skelhub` or the `skelhub` console script.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py tests/test_graph_visualization.py`
- `.venv/bin/python -c "from skelhub.visualization.graph_viewer import _build_optional_dependency_error; print(_build_optional_dependency_error(...))"` to confirm the richer diagnostic output

7. Remaining risks or recommended next steps

- After reinstalling with `python -m pip install -e .[graphviz]`, re-run the viewer with `python -m skelhub graphviz ...`; if the Qt ABI error persists, inspect and trim `LD_LIBRARY_PATH` or unload conflicting Qt environment modules before retrying.

## 2026-04-14 00:00:02 AEST

1. Summary of what changed

- Debugged the `skelhub graphviz` installation failure path and confirmed the main issue was interpreter/environment mismatch rather than a broken extra declaration.
- Improved the graph viewer import guard so missing optional dependencies now report the active interpreter, the specific missing packages, and the correct same-interpreter install command.
- Updated installation guidance to prefer `python -m pip install -e .[graphviz]` and same-interpreter execution so the viewer path is easier to recover in mixed-environment setups.

2. Files added, removed, or modified

- Modified `skelhub/visualization/graph_viewer.py`.
- Modified `tests/test_graph_visualization.py`.
- Modified `README.md`.

3. Architecture decisions made

- Kept the fix focused on the visualization dependency-loading path without changing unrelated CLI or backend behavior.
- Preserved lazy optional imports for Qt while making the failure message environment-aware instead of implying that any editable install should have been sufficient.

4. Assumptions

- The most common failure mode for this command is that users install SkelHub with one interpreter but invoke a different `skelhub` console script from `PATH`.
- Reporting the active interpreter path in the error is acceptable and useful for debugging package-environment mismatches.

5. Limitations

- This patch does not automatically repair broken shell environments; it improves diagnosis and guidance so the user can install extras into the correct interpreter.
- The viewer still requires the optional `graphviz` extras and a desktop-capable environment for the interactive window itself.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py tests/test_graph_visualization.py`
- `.venv/bin/python -m skelhub graphviz --help`

7. Remaining risks or recommended next steps

- After reinstalling with `python -m pip install -e .[graphviz]`, verify that `which skelhub` and `python -c "import sys; print(sys.executable)"` point into the same environment before retrying the command.

## 2026-04-14 00:00:01 AEST

1. Summary of what changed

- Added a lightweight Qt-based GraphML viewer under `skelhub.visualization` for interactive 3D graph inspection.
- Extended the unified CLI with `skelhub graphviz`, including `--edge_thickness` and `--node_size` appearance controls.
- Updated framework-facing documentation and package exports so the viewer is discoverable without changing the existing run or evaluation paths.

2. Files added, removed, or modified

- Added `skelhub/visualization/graph_viewer.py`.
- Modified `skelhub/visualization/__init__.py`, `skelhub/api.py`, `skelhub/__init__.py`, and `skelhub/cli/main.py`.
- Modified `pyproject.toml` to add optional `graphviz` extras for the Qt viewer dependencies.
- Modified `README.md`, `docs/architecture.md`, and `tests/test_framework_cli.py`.
- Added `tests/test_graph_visualization.py`.

3. Architecture decisions made

- Kept GraphML parsing and rendering isolated inside `skelhub.visualization` rather than mixing viewer logic into evaluation or postprocessing code.
- Reused the existing SkelHub GraphML coordinate convention, expecting node attributes `X`, `Y`, and `Z` first, with small compatibility fallbacks for lowercase axes and legacy `v_coords`.
- Made Qt imports lazy and optional so normal package installation and existing CLI commands keep their current behavior unless the viewer is explicitly invoked.

4. Assumptions

- The intended GraphML inputs are SkelHub-generated or SkelHub-compatible graphs that carry explicit 3D node coordinates.
- Adding Qt support as an optional extra is preferable to making GUI dependencies mandatory for all SkelHub users.

5. Limitations

- The interactive window requires optional GUI dependencies from `pip install -e .[graphviz]`.
- The viewer does not attempt automatic layout for graphs missing spatial metadata; it fails with a clear error instead.
- GUI launch behavior was validated through non-interactive loading and CLI smoke coverage in this headless workspace rather than a full windowed manual session.

6. Tests run

- `python -m py_compile skelhub/visualization/graph_viewer.py skelhub/cli/main.py skelhub/api.py tests/test_graph_visualization.py tests/test_framework_cli.py`
- `.venv/bin/python -m skelhub graphviz --help`
- `.venv/bin/python -c "..."` smoke check confirming `load_graph_visualization_data()` loads a minimal GraphML file with `X/Y/Z` node coordinates and returns the expected node and edge arrays.
- `.venv/bin/python -c "..."` smoke check confirming `python -m skelhub graphviz --input missing.graphml` exits with code `2` and emits the expected missing-coordinate error.
- Attempted `pytest tests/test_graph_visualization.py tests/test_framework_cli.py`, but the workspace's installed `pytest` stack still fails before test collection with the pre-existing `AttributeError: __spec__` issue in `py`/`pytest`.

7. Remaining risks or recommended next steps

- Run the viewer manually in a desktop-enabled environment after installing the optional Qt extras to confirm the interaction feel and default sizing on real data.

## 2026-04-14 00:00:00 AEST

1. Summary of what changed

- Added a new `lee94` algorithm backend under `skelhub.algorithms.lee94` as a thin framework adapter around `scikit-image`'s Lee-method skeletonization.
- Registered and exposed the new backend through the shared algorithm registry, package exports, framework API, and unified CLI so it can be selected with `skelhub run --algorithm lee94`.
- Added lightweight framework tests and updated docs so SkelHub no longer reads as MCP-only.

2. Files added, removed, or modified

- Added `skelhub/algorithms/lee94/config.py`, `skelhub/algorithms/lee94/backend.py`, and `skelhub/algorithms/lee94/__init__.py`.
- Modified `skelhub/algorithms/__init__.py`, `skelhub/api.py`, and `skelhub/cli/main.py` for package-level exposure and registry-backed execution.
- Modified `skelhub/io/nifti_writer.py` so the unified API path accepts `Path` outputs as advertised.
- Added `tests/test_lee94_backend.py`.
- Modified `tests/test_framework_core.py` and `tests/test_framework_cli.py`.
- Modified `README.md`, `docs/architecture.md`, and `docs/algorithms.md`.

3. Architecture decisions made

- Kept Lee94 backend-specific logic isolated in its own backend package rather than folding thinning behavior into framework core or evaluation code.
- Used the same backend contract as MCP: a backend class with `name`, `build_config`, and `run`, returning a standardized `SkeletonResult`.
- Switched CLI/API registration bootstrap to import `skelhub.algorithms` as a package-level registration point rather than importing only MCP explicitly.

4. Assumptions

- The requested Lee94 backend should operate on the same normalized NIfTI input path already used by the framework.
- Thresholding normalized input at `0.5` is an acceptable minimal config layer for a backend that requires binary foreground input.

5. Limitations

- The Lee94 backend validates only 3D inputs and raises clearly on non-3D volumes.
- In this workspace, the default `python` interpreter does not currently have `scikit-image` installed, so runtime validation had to use an alternate available interpreter.

6. Tests run

- `python -m py_compile ...` over the modified `skelhub/` package and updated test files.
- `conda run -p /scratch/project/simvascmri/conda_envs/vessel_boost python -m skelhub run --algorithm lee94 --input /scratch/user/uqmxu4/Tools/SkelHub/test_data/small_test_data/CLIP_MASKED_sub_160um_seg.nii.gz --output /scratch/user/uqmxu4/Tools/SkelHub/test_outputs/skelhub_lee94_small.nii.gz --verbose`
- `conda run -p /scratch/project/simvascmri/conda_envs/vessel_boost python -m skelhub run --algorithm mcp --input /scratch/user/uqmxu4/Tools/SkelHub/test_data/small_test_data/CLIP_MASKED_sub_160um_seg.nii.gz --output /scratch/user/uqmxu4/Tools/SkelHub/test_outputs/skelhub_mcp_small_regression.nii.gz --min-object-size 1 --verbose`
- Direct framework smoke script covering `list_backends()`, `get_backend("lee94")`, `run_algorithm_from_path(..., algorithm="lee94", ...)`, and output non-emptiness on the bundled small dataset.
- `conda run -p /scratch/project/simvascmri/conda_envs/vessel_boost python -m skelhub run --help` to confirm the CLI advertises both `lee94` and `mcp`.

7. Remaining risks or recommended next steps

- Once a normal `pytest` environment is available, run the full test suite including the new Lee94 tests through the standard runner instead of the current smoke-test path.
- If additional non-MCP backends are added, consider grouping backend-specific CLI arguments more explicitly, but that was intentionally left lightweight in this patch.

## 2026-04-13 17:20:28 AEST

1. Summary of what changed

- Removed the pre-refactor top-level MCP implementation tree: `core/`, `io/`, `utils/`, and the legacy `main.py`.
- Kept the active MCP backend entirely under `skelhub/algorithms/mcp/` and updated tests to import and exercise that package path directly.
- Added a CLI alias so both `--max-iterations` and `--max-iteration` route to the same MCP framework parameter.

2. Files added, removed, or modified

- Removed `core/*.py`, `io/*.py`, `utils/*.py`, and `main.py`.
- Modified `skelhub/cli/main.py` to accept `--max-iteration` as an alias for `--max-iterations`.
- Modified the legacy algorithm tests in `tests/` to import from `skelhub.algorithms.mcp` and to invoke `python -m skelhub` instead of the deleted top-level CLI wrapper.
- Updated `MCP_AGENT.md` and `MCP_ALGORITHM.md` with notes that map their historical path references to the current backend location.

3. Architecture decisions made

- Chose to remove the redundant top-level MCP code completely now that the framework package is the sole supported implementation path.
- Kept MCP-specific runtime logic isolated under `skelhub/algorithms/mcp/` rather than recreating any compatibility shims for the deleted directories.

4. Assumptions

- The requested cleanup was intended to remove the old standalone MCP code tree entirely, not keep duplicate wrapper modules around it.
- The requested command spelling `--max-iteration` should be supported as-is, so I added it as a CLI alias rather than treating it as a user typo.

5. Limitations

- `pytest` is still blocked in this environment by the existing local Python packaging issue (`AttributeError: __spec__` inside the installed `py`/`pytest` stack), so automated test execution still cannot run through the normal test runner here.
- `MCP_AGENT.md` and `MCP_ALGORITHM.md` still describe the historical MCP module layout in detail; they now include mapping notes, but they were not fully rewritten line-by-line in this cleanup pass.

6. Tests run

- `python -m py_compile ...` across the active `skelhub/` package and top-level test modules after the cleanup.
- `/tmp/skelhub_cli_venv/bin/skelhub run --help` to confirm the console entrypoint remains available and exposes the MCP CLI.
- `/tmp/skelhub_cli_venv/bin/skelhub run --algorithm mcp --threshold-scale 1.0 --dilation-factor 2.0 --max-iteration 200 --verbose -i ./test_data/synthetic_lsys_data/seg_sub015_i10_con_order1_test_11.nii -o ./test_outputs/test_11/skhub_11_ts_1_df_2_temp.nii`
- `cmp -s` plus SHA-256 and NIfTI array comparison against `./test_outputs/test_11/skhub_11_ts_1_df_2.nii`

7. Remaining risks or recommended next steps

- Repair the local `pytest` environment so the updated tests can be executed through the normal runner again.
- If these MCP design docs should become fully framework-native references, convert all explicit old-path mentions in `MCP_AGENT.md` and `MCP_ALGORITHM.md` to `skelhub/algorithms/mcp/*` in a future docs pass.

## 2026-04-13 14:50:19 AEST

1. Summary of what changed

- Refactored the repo into an initial SkelHub framework package under `skelhub/` with shared core models, a backend registry, unified CLI entrypoints, and a framework-level evaluation placeholder.
- Integrated the current MCP implementation under `skelhub.algorithms.mcp` using package-safe imports and a thin adapter that returns a shared `SkeletonResult`.
- Kept the refactor non-destructive by retaining the legacy top-level layout and routing `main.py` through the new framework CLI path.

2. Files added, removed, or modified

- Added `pyproject.toml`.
- Added framework package files under `skelhub/cli`, `skelhub/core`, `skelhub/io`, `skelhub/evaluation`, and placeholder namespace packages for future layers.
- Added MCP backend files under `skelhub/algorithms/mcp/` by copying the current implementation into the new backend namespace and fixing imports there.
- Added `docs/architecture.md`, `docs/algorithms.md`, and `docs/evaluation.md`.
- Replaced the top-level `README.md` with a framework-oriented version.
- Modified `main.py` into a compatibility wrapper for `skelhub run --algorithm mcp`.
- Added framework-focused tests in `tests/test_framework_core.py`, `tests/test_framework_cli.py`, and `tests/test_evaluation_placeholder.py`.

3. Architecture decisions made

- Chose a thin backend adapter so MCP-specific orchestration and metadata remain isolated under `skelhub.algorithms.mcp` instead of leaking into the framework core.
- Standardized framework outputs around `VolumeData`, `SkeletonResult`, `GraphResult`, and `EvaluationResult`.
- Exposed the new primary user flow through `skelhub run` and `skelhub evaluate`, while keeping legacy entrypoints available as wrappers for compatibility.

4. Assumptions

- The requested `MCP_AGENTS.md` corresponds to the repository file `MCP_AGENT.md`, because no `MCP_AGENTS.md` file exists in the checkout.
- Preserving MCP behavior means preserving the current implementation path documented in `MCP_ALGORITHM.md`, including the existing safety and reporting behavior.
- Keeping the top-level legacy modules in place is preferable for a non-destructive first refactor, even though the framework package is now the intended primary path.

5. Limitations

- The evaluation subsystem is only a placeholder and does not compute metrics yet.
- The console command `skelhub` is provided through `pyproject.toml`, so it becomes available after package installation; local no-install execution is via `python -m skelhub`.
- Legacy top-level MCP modules are still present for compatibility, so the repo temporarily contains both the framework package and the original layout.

6. Tests run

- `python -m py_compile main.py ...` over the new `skelhub/` package and new framework tests to catch syntax issues after the refactor.
- `python -m skelhub run --algorithm mcp --input /scratch/user/uqmxu4/Tools/SkelHub/test_data/small_test_data/CLIP_MASKED_sub_160um_seg.nii.gz --output /scratch/user/uqmxu4/Tools/SkelHub/test_outputs/skelhub_mcp_small.nii.gz --min-object-size 1 --verbose`
- `python -m skelhub evaluate --pred /scratch/user/uqmxu4/Tools/SkelHub/test_outputs/skelhub_mcp_small.nii.gz`
- `python /scratch/user/uqmxu4/Tools/SkelHub/main.py -i /scratch/user/uqmxu4/Tools/SkelHub/test_data/small_test_data/CLIP_MASKED_sub_160um_seg.nii.gz -o /scratch/user/uqmxu4/Tools/SkelHub/test_outputs/skelhub_mcp_small_legacy.nii.gz --min-object-size 1`
- Direct framework smoke script confirming backend registration, MCP config validation, and evaluation placeholder loading.
- Attempted `pytest` and `python -m pytest` for the new framework tests, but the local Python environment has a broken `pytest` installation (`AttributeError: __spec__` from the installed `py` package shim), so those automated test invocations could not run in this environment.

Test outcomes:

- The framework MCP run completed successfully on the requested small dataset.
- The resulting output NIfTI was non-empty with `50` nonzero voxels and unique values `[0.0, 1.0]`.
- Verbose MCP output reported `1` object and `3` accepted branches.
- The framework evaluation placeholder loaded the produced skeleton and reported success.
- The legacy `main.py` compatibility wrapper also produced an output file successfully.

7. Remaining risks or recommended next steps

- Add metric implementations only after the framework result schema and standardized output conventions settle.
- Decide later whether to retire the legacy top-level MCP modules once downstream users have moved to `skelhub`.
- Repair or replace the local `pytest` environment so the new and legacy test suites can be exercised through their normal runner again.

## Milestone 1

- NIfTI load and save utilities.
- CLI that reads an input volume and writes an output volume unchanged.
- Multi-object decomposition scaffolding and synthetic fixture generation.

## Milestone 2

- FDT computation for binary volumes using `scipy.ndimage.distance_transform_edt`.
- Fuzzy FDT propagation for fuzzy-valued volumes using explicit weighted boundary-to-interior relaxation.
- fCMB detection with 26-neighbour comparisons.
- Non-interactive visualization output for the synthetic straight-tube acceptance check.

## Milestone 3

- LSF computation, with zero response outside the fCMB set and support for strong quench voxel detection via `LSF > 0.5`.
- Geodesic distance computation over object voxels only, using Dijkstra and 26-neighbour Euclidean step lengths.

## Milestone 4

- Minimum-cost path extraction using Dijkstra with 26-neighbour connectivity and the LSF-weighted step-cost from `AGENT.md`.
- Synthetic straight-tube and sharp-corner path verification to confirm the returned voxel path stays inside the object support and follows the expected medial route.

## Milestone 5

- Local scale-adaptive dilation implemented with 26-neighbour Euclidean propagation constrained to the object mask and seeded by `2 * FDT` along a branch.
- Branch significance helper added to sum LSF only over the unmarked portion of a candidate branch.
- Straight-tube acceptance checks added to confirm centreline dilation recovers approximately the full tube cross-section, with a small tolerance for discretisation.

## Milestone 6

- Full end-to-end single-object skeleton extraction implemented in `core/skeleton.py` following Step 8 from `AGENT.md`.
- Single-object subtree discovery added in `utils/connected_components.py` using 26-connected component labelling on `(O - O_marked)`.
- Per-object root detection added in `utils/root_detection.py` with both `max_fdt` and `topmost` strategies.
- Volume-wide orchestration added in `utils/multi_object.py` so disconnected objects are decomposed, skeletonized independently, and merged back together.
- CLI wiring in `main.py` now runs the Milestone 6 pipeline and supports `--verbose` progress reporting.
- Synthetic Milestone 6 acceptance tests now save non-interactive skeleton figures to `outputs/figures_m6/`.

## Milestone 7

- Added an optional `dilation_factor` argument to `core/dilation.py::local_scale_adaptive_dilation()`, `core/skeleton.py::extract_skeleton()`, and `utils/multi_object.py::skeletonize_volume()`, with CLI exposure as `--dilation-factor` in `main.py`.
- Updated the `marked_mask` generation path so the initial root dilation and each accepted-branch dilation can use a configurable scale factor without changing existing callers.
- Preserved the default behavior by keeping the default dilation factor at `2.0`, which matches the prior hard-coded `2 * FDT(p)` rule.
- Profiled the Milestone 6 pipeline and confirmed the main runtime hotspots are the geodesic Dijkstra solve, the minimum-cost path Dijkstra solve, and branch dilation.
- Reduced a major Dijkstra bottleneck in `core/skeleton.py` by computing geodesic distance once per outer iteration instead of once per subtree. This is safe because all subtrees in a given iteration use the same `O_marked`.
- Preserved the existing heap-based wavefront implementation for local scale-adaptive dilation in `core/dilation.py`. It already replaces the naive convergence loop from the paper with an equivalent priority-queue propagation, so no broader rewrite was needed.
- Added `--max-iterations` to `main.py` with default `200` so pathological objects stop safely instead of looping indefinitely.
- Extended verbose runtime reporting so each object now logs its index and label, total iteration count, branches added per iteration, total significant branches detected, and wall-clock runtime.
- Added a final verbose summary across all objects including average iterations per object, total branches, and the reference band `[log2(N), sqrt(N)]` for `N` terminal branches.
- Added Milestone 7 tests to confirm automatic output-directory handling, verbose summary content, and explicit reporting when the iteration cap is reached.
- Investigated a late-iteration stagnation on synthetic acceptance case `test_11`. The diagnosed culprit is a prolonged no-progress phase in the main skeleton-growth loop after weak branch rejection: `O_marked` and the skeleton stop growing, but the loop can remain busy in repeated rejection work instead of exiting promptly.
- Narrowed a separate `test_11` hang to `core/geodesic.py::compute_geodesic_distance()`: the Dijkstra heap could grow pathologically because the relax step compared a higher-precision candidate against a `float32` distance array, allowing repeated re-enqueueing of voxels whose stored distance did not actually improve after assignment.
- Applied the minimal geodesic fix by casting each tentative distance to the array dtype before the relax comparison and heap push, so voxels are only re-enqueued when the stored `float32` distance strictly improves. This preserves the existing algorithm and queue structure while restoring normal heap draining.
- Tried a subtree-local alternate-candidate fix for rejected branches, but did not keep it because it changed late-phase behaviour without giving a reliable clean completion in this environment.
- Added a progress-based active safety fuse in `core/skeleton.py` as a fallback safeguard. After each accepted branch, the fuse is reset. If there is no skeleton-growth progress for `10s`, it arms a `60s` countdown. If progress still does not resume, it interrupts the current object safely, keeps the partial skeleton as-is, and logs that the output may be incomplete.
- Re-ran `python main.py -i ./test_data/synthetic_lsys_data/seg_sub015_i10_con_order1_test_11.nii -o ./test_outputs/skel_m7_synthetic_11.nii.gz --verbose` after adding the fuse. Object 1 hit the fuse during the late no-progress phase, exited safely with a partial skeleton warning, object 2 completed normally, and the overall command finished without error.
- Re-ran `python main.py -i ./test_data/synthetic_lsys_data/seg_sub015_i10_con_order1_test_11.nii -o ./test_outputs/skel_m7_synthetic_11.nii.gz --verbose` after the geodesic fix. The command completed normally, `compute_geodesic_distance()` no longer trapped execution in a runaway heap-growth phase, both objects finished, and the clock fuse did not trigger.

## Development Notes

Refresh the synthetic test inputs:

```bash
python tests/fixtures/generate_fixtures.py
```

Run the Milestone 2 and Milestone 3 tests:

```bash
pytest tests/test_distance_transform.py tests/test_maximal_balls.py tests/test_lsf.py tests/test_geodesic.py
```

Run the Milestone 4 tests:

```bash
pytest tests/test_path_cost.py
```

Run the Milestone 5 tests:

```bash
pytest tests/test_skeleton.py
```

Run the Milestone 6 synthetic acceptance tests:

```bash
pytest tests/test_skeleton.py tests/test_multi_object.py
```

Run the Milestone 7 reporting and safety-cap tests:

```bash
pytest tests/test_skeleton.py tests/test_multi_object.py tests/test_milestone7.py
```

Run the broader acceptance checks:

```bash
pytest
```

The Milestone 2 visualization tests save images to `outputs/milestone2/`. These figures show the straight-tube input object, the FDT slice, and the fCMB mask overlaid for quick inspection in non-interactive environments.

`compute_fdt` accepts either binary inputs or fuzzy membership volumes in `[0, 1]`. For binary inputs it uses the EDT fast path. For fuzzy inputs it uses an explicit weighted shortest-path propagation from the object boundary, rather than thresholding the data to binary.

`compute_lsf(volume, fdt)` implements the paper's local significance factor equation over the full 26-neighbourhood. It measures how strongly a voxel behaves like a collision point of independent fronts; the result is constrained to zero outside the fCMB set, and `LSF > 0.5` identifies strong quench voxels.

`compute_geodesic_distance(object_mask, source_mask)` computes purely geometric geodesic distance within the object support using Dijkstra's algorithm. It uses Euclidean 26-neighbour step lengths (`1`, `sqrt(2)`, `sqrt(3)`) and leaves voxels outside the object, or unreachable object voxels, at `np.inf`.

To regenerate the visualization outputs manually:

```bash
pytest tests/test_distance_transform.py tests/test_maximal_balls.py
ls outputs/milestone2
```

The Milestone 6 synthetic acceptance figures are written to `outputs/figures_m6/`. They include:

- `y_tube_overlay.png`
- `y_tube_noisy_overlay.png`
- `two_tubes_overlay.png`

Run the real-data Milestone 6 acceptance command:

```bash
python main.py -i ./test_data/smaller_patch_160/CLIP_MASKED_sub_160um_seg.nii.gz -o ./outputs/skel_m6.nii.gz --verbose
```

This writes the real-data skeleton output to `outputs/skel_m6.nii.gz`. The verbose log reports the number of objects found, per-object branch acceptance progress, and the final skeletal branch count.

Milestone 7 verbose output adds:

- per-object `iterations=...`
- per-object `branches_added_per_iteration=[...]`
- per-object `total_branches=...`
- per-object `time=...s`
- final `average_iterations_per_object=...`
- final `complexity_band=[log2(N)=..., sqrt(N)=...]`

Run the Milestone 7 synthetic acceptance commands:

```bash
python main.py -i ./test_data/synthetic_lsys_data/seg_sub015_i10_con_order1_test_11.nii -o ./test_outputs/skel_m7_synthetic_11.nii.gz --verbose
python main.py -i ./test_data/synthetic_lsys_data/seg_sub015_i10_con_order1_test_12.nii -o ./test_outputs/skel_m7_synthetic_12.nii.gz --verbose
python main.py -i ./test_data/synthetic_lsys_data/seg_sub015_i10_con_order1_test_13.nii -o ./test_outputs/skel_m7_synthetic_13.nii.gz --verbose
```

Run the Milestone 7 real-data acceptance command:

```bash
python main.py -i ./test_data/bigger_patch/bigCLIP_MASKED_sub_160um_seg.nii.gz -o ./test_outputs/skel_m7.nii.gz --verbose
```

Profiling summary:

- Before the Milestone 7 loop change, the noisy synthetic Y-tube profile spent about `0.126s` in `compute_geodesic_distance`, `0.120s` in dilation, and `0.087s` in minimum-cost path extraction during a `~1.50s` end-to-end cProfile run.
- After the change, the same profile spent about `0.125s` in `compute_geodesic_distance`, `0.123s` in dilation, and `0.088s` in minimum-cost path extraction during a `~1.40s` end-to-end cProfile run, while preserving the Milestone 6 branch outputs.
- The key improvement is algorithmic scaling: geodesic distance is no longer recomputed redundantly for every subtree within the same iteration, which matters much more on larger multi-subtree objects than on the small synthetic fixture.

## Paper/Algorithm Comparison (2026-04-01)

Compared sources:

- `ALGORITHM.md` (repository workflow documentation)
- `1-s2.0-S0167865515001063-main.pdf` (Pattern Recognition Letters 76 (2016) 32-40)
- Current implementation in `core/` + `utils/` + `main.py`

Discrepancies found:

- MCP step-cost denominator form differs from the paper equation.

  - Paper Eq. (6) is written as: `SC(p,q) = |p-q| / (epsilon + (average(LSF(p), LSF(q)))^2)`.
  - Implementation in `core/path_cost.py` uses: `SC(p,q) = |p-q| / (epsilon + average_lsf)^2`.
  - This changes the numerical weighting unless `epsilon` is negligible.
- CLI default dilation factor does not match the documented/paper-consistent seed scale.

  - Paper Section 2.3 and `ALGORITHM.md` describe branch dilation seeded by `2 * FDT(p)`.
  - Implementation supports a configurable factor (intentional extension), but `main.py` currently sets `--dilation-factor` default to `1.5` while the help text says `Default: 2.0`.
  - Net effect: running CLI with defaults does not follow the documented default rule.
- Additional stopping criteria exist in code but not in the paper algorithm.

  - Paper termination is based on: full object coverage, or no significant branch from remaining strong quench voxels.
  - Implementation adds `--max-iterations` hard cap and a time-based safety fuse in `core/skeleton.py`.
  - This is a workflow discrepancy from the paper (an engineering safeguard), and can terminate with partial skeleton in pathological cases.

No discrepancy found in these core parts:

- fCMB inequality form and 26-neighbour use.
- LSF definition and strong-quench criterion (`LSF > 0.5`).
- Multi-branch-per-iteration subtree strategy.
- Branch significance accumulation over unmarked region and scale-adaptive threshold base form `3 + 0.5 * FDT(p_v)` (code applies optional multiplier `threshold_scale`, default `1.0`).
