# Reproducing the R20 study

Work from the studies/crossfit-r20 directory in a fresh checkout of this branch. All commands use local files. The entry point creates a new recheck directory and leaves the recorded runs intact. No network access, package installation, service credentials or GPU are required.

## Choose a verification level

| Command | Work performed |
|---|---|
| `sh run.sh offline` | Check release hashes, pre-scoring manifests, the two decision ledgers and raw clocks. Recalculate metrics, intervals and summary CSVs for both stages and compare the files byte for byte. No training. |
| `sh run.sh folds` | Also regenerate all inputs and partitions and refit the inexpensive models. Recalculate the held-out statistics using augmented least squares. No neural training. |
| `sh run.sh train` | Rerun both experiments with new output directories, then audit their decisions and recompute the fold statistics. All policies train independently. |

The recorded machine used Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, threadpoolctl 3.6.0, Pillow 13.0.0, scikit-learn 1.8.0 and Matplotlib 3.10.8 on x86-64 with one OpenBLAS thread. See [device details](records/device.json). The shell script uses sh, mktemp, sha256sum and cmp. Even the offline path imports the Python modules and locates the installed sample-data packages. Folds and train also require the two bundled images below. Timing and timing-based hashes change between runs. Different numerical libraries can cause rounding differences in regenerated CSVs.

For a fresh run compare the selected outputs and training steps in decisions.csv, the sums of squared errors in sums.csv, and the family summaries in panels.csv. Never replace the original clocks with timings from another device.

## Inputs and isolation

The primary entry points are run.py, inputs.py and gate.py. The follow-up uses follow.py, stress20.py and axisgate.py. The remaining baseline modules provide local definitions carried forward from earlier studies. Do not run their standalone experiments as part of this protocol.

The first eight synthetic families come from residual.challenge and the others from inputs.synth or stress20.synth. The input generator in transfer/training.py uses a seed vector containing 20261218, 9357 and the case seed. Inputs begin in [-1, 1]. The directions have norm equal to the square root of three. Dependence changes are induced by rank reordering. The coefficient in the ordering process need not equal the resulting Pearson correlation. Input draws are shared across families in each seed. Noise draws are paired across test conditions. Fit target scaling on the training sample alone.

The shared network has 16 inputs, 64 tanh units and six outputs. Adam uses a batch size of 128. Matched policies share initialization and batch indices but fit their own parameters. The low-cost bank includes linear ridge, training means, squared features, fixed random features and a one-dimensional calibration curve. The image task also allows neighbor interpolation.

The image files are sklearn/datasets/images/china.jpg and matplotlib/mpl-data/sample_data/grace_hopper.jpg. The original image hashes and split sizes are in [image_sources.json](records/image_sources.json). Convert each image to grayscale and split it into disjoint 8 by 8 blocks. With zero-based coordinates take the Cartesian product of rows 1, 3, 5, 7 and columns 1, 3, 4, 6 as inputs. Predict rows 2, 4, 6 at columns 3 and 4.

In image_map.csv, part -1 denotes training, -2 the spatial gap, -3 removed duplicates, 0 through 3 the A folds, 4 validation B and 5 external testing. Assign validation regions of five by eight blocks by sorting region hashes and alternating between A and B. Deduplicate identical inputs across partitions with training priority. The 2,880 training, 600 A and 600 B blocks all use the known source image. The 4,800 test blocks come from the held-out image. This split differs from earlier studies, so cross-round error differences do not isolate a policy effect.

## Audit trail

| Location | Contents |
|---|---|
| records, followrecords | Primary and follow-up decisions, raw clocks, assignments, data hashes, validation, fold statistics and test squared errors |
| results, followresults | Per-seed and per-family results, pooled scopes, probe statistics and paired intervals |
| oof, followoof | Maximum deviations per fold from the second numerical implementation |
| comparison.csv, extra.csv | English output-level summaries for the two stages |
| PLAN.md, FOLLOWUP.md | Separate protocols for the two stages |
| PROVENANCE.md | Original plan hashes and changes made for this edition |

- decisions.csv uses bit masks for screen, extra and probe_mask. T1 is the least significant bit. A probe mask of -1 means the probe did not run. Zero means that it ran and no output passed. The fields picks and net_used describe final selection.
- clocks.csv records all timing observations. Compute the median within each skipped case before averaging across seeds. Never add the times of different test conditions. They reuse one training decision.
- validation.csv holds per-output errors for each candidate on A and B. folds.csv records the selected baseline and sufficient statistics for each held-out prediction. Check that after equals before plus pred2 minus twice cross. The probe table's r2 is the proportional decline in residual squared error and can be negative.
- locked.sha256 was written before test scoring. Generation may construct held-out arrays earlier, but the selection functions only receive training data, A, B and their metadata. Take the square root of each test squared-error sum divided by its sample count. Then average across outputs and cases.
- paired.csv contains 95% percentile intervals from 5,000 paired resamples of entire seeds. The primary contrast is cf minus the named alternative. The follow-up contrast is axis minus the named alternative. False starts and misses are proportions of all cases in the scope. Keep the stages separate.
- The original R19 reference uses its own step count. Any raw confusion fields for exact describe its launch decisions under matched-step labels. The English summaries leave these fields blank. The field ms_wasted sums full times of false-start cases and does not estimate net savings.
- The multiply-accumulate estimate is a budget proxy. For n rows in A and d = 72, the cross-fit allowance is 4(2d^3 + 12d^2) + 3n(d^2 + 6d) + 6nd + 50nd. The directional arm reserves the same allowance and checks a separate cost estimate in axisgate.py. Wall time excludes file access, generation, independent verification and test scoring.

## Follow-up ablation and independent calculation

ablate.py combines the per-seed and probe records for two feature sets and two acceptance thresholds. The weak threshold is the primary rule, and the strong threshold applies the network's A margin. The random-feature shortcut remains in both. Only cf with the weak threshold and axis with the strong threshold were timed. The other two cells reuse the matching always or light output. See followresults/ablation_cases.csv and followresults/ablation.csv.

audit.py and followaudit.py check eligibility, branch identity, adoption, cost, times and errors from the ledgers. crosscheck.py and followcheck.py independently solve the held-out regressions with an augmented least-squares system. The latter also recomputes directional projections and eigendecomposition. Both reuse the same low-cost predictor definitions. This verifies numerical implementation on the same data and does not add independent observations.
