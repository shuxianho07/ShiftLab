# Primary protocol for ShiftLab R20

The design was fixed on December 22, 2026, in Toronto, before the primary experiment. This English rendering was prepared after the run. [Provenance](PROVENANCE.md) identifies the original protocol and distinguishes it from the translated copy.

## Question and success criterion

Does cross-fitting a prediction of signed residuals avoid starting a shared network just because the remaining error is large? Success requires fewer false starts in the four designated high-noise families and no increase in total missed opportunities across the full IID panel, relative to the step-matched R19 policy. Report time and error even if the count-based criterion passes.

## Samples

Use seeds 300 through 315. For each seed, pair input draws, latent directions, noise draws where applicable, and network initialization across 12 mechanisms. Retain the eight R19 mechanisms lin, energy, dense, pairs, blend, sparse, noise, and noisy. Add four mechanisms.

- hetero applies a single saturating projection per output with noise standard deviation 0.10 + 0.50 times the absolute first input.
- loudblend and loudsparse use the two-direction generators with noise standard deviation 0.35. In loudsparse only the fourth output depends on two directions.
- hidden adds a second projection with weight 0.7 and noise standard deviation 0.03. Other outputs do not directly expose this extra direction.

The designated high-noise panel consists of noisy, hetero, loudblend, and loudsparse. Pure noise is a separate negative control. Use 2,048 training rows, 512 validation rows for A, 512 for B, and 2,048 test rows. Standardize each target with training statistics. IID is primary. For pos80, reorder each test column to change dependence while preserving its empirical marginal exactly. For high80, also multiply the reordered inputs by the square root of three. These are paired stress tests.

For an external diagnostic, use china.jpg for training and validation and reserve grace_hopper.jpg for a new grayscale interpolation test. Use disjoint 8 by 8 blocks, 16 inputs and six targets. Train on block rows 0 through 35, leave a gap of two rows, and validate from row 38 onward. Group neighboring validation blocks before assigning A, B and the four folds. Remove exact input duplicates across partitions, giving precedence to earlier development partitions. Exclude external rows that overlap development inputs. Never adjust the development data using the external image. Sixteen initializations concern one image pair. Report this case separately from synthetic results.

## Decisions

Keep the R19 low-cost candidates, acceptance rules and shared network. The light arm skips the network. The always arm trains it in every case. The r19 arm uses the random-feature and curve triggers. The cf arm keeps the random-feature trigger and replaces the curve trigger with this test of all six residuals.

1. Fit all low-cost candidates on the training set alone. Split A into four folds.
2. For each held-out fold and target, choose the low-cost baseline with the lowest RMSE on the other three folds. On those three folds predict its signed residual, observed minus predicted.
3. Standardize the six linear predictions using training statistics to obtain Z. Use 72 features comprising Z, tanh(2Z), and tanh(2(Zi +/- 0.6Zj)) for each ordered pair of distinct indices. Estimate feature scaling, intercept and ridge coefficients on the three fitting folds only. Set the penalty to 0.05 times their sample count.
4. On the held-out fold compare the selected baseline against that same baseline plus its predicted residual. Pool squared errors across folds. Trigger if any single output reduces squared error by at least 2.5%, reduces NRMSE by at least 0.005, and improves on at least three folds.
5. Use this correction only for screening. B cannot trigger a launch. Fit at most one shared network and decide adoption per output using the original A and B criteria. Seal all decisions and checksums before scoring tests.

Reserve the same probe allowance for always, r19 and cf to keep their training steps equal. Also run exact with the original R19 step allowance. Keep each policy within 25% of the original candidate pool's estimated multiply-accumulate count. Reserve work for transformations, four centered ridge solves, predictions and error calculations. Measure CPU and wall time separately. Rotate policy order and use one BLAS thread. Time one run on launched branches and take the median of five repetitions on skipped branches. Exclude input loading, data generation and final test scoring.

## Evaluation

For each family, seed and test condition, subtract the six light NRMSEs from their always counterparts to form d. Label a launch worthwhile if the mean of d is at most -0.01 or the minimum is at most -0.05, subject to both a mean of at most 0.01 and a maximum of at most 0.05. Compute these labels after selection. Distinguish a false start from a launch with zero network outputs adopted.

Report false starts, misses, unused launches, the largest failures, per-output and macro NRMSE, and measured time. Resample whole paired seeds 5,000 times for percentile intervals. Do not count outputs or stress conditions as independent replicates. Any design proposed after seeing the primary results belongs to a separate analysis.
