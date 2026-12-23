# Follow-up protocol for ShiftLab R20

This study was designed after the primary results and fixed separately before evaluating new seeds. This English edition was prepared after both stages. See [provenance](PROVENANCE.md).

## Motivation

The first cross-fit policy missed four costly launches when six fitted scores obscured an additional direction. A small residual improvement on the external image also triggered a network that failed adoption. Test whether looking beyond the fitted scores and requiring larger improvements helps.

## Directional residual probe

Keep the original random-feature shortcut. Otherwise, for each fold and output, select a low-cost baseline using the other three folds. Let r be the signed residual, Z the standardized fitted linear score for this output and X the input matrix.

1. Remove the component of X along the unit linear coefficient vector. Center the remaining columns using the three fitting folds.
2. Form the second-moment matrix of these remaining inputs weighted by r times tanh(Z) on the fitting folds. Project onto the eigenvector with largest absolute eigenvalue. Standardize this new score h using the same fitting folds.
3. Regress the residual on eight features. Use Z, h, tanh(2Z), tanh(2h), tanh(2(Z +/- 0.75h)) and tanh(2(Z +/- 1.5h)). Fit feature standardization, the intercept and ridge regression on fitting folds, with penalty 0.0025 times the fitting sample count.
4. Score the held-out rows. Require improvement in at least three folds and a pooled NRMSE drop of at least the larger of 0.02 and 5% of baseline NRMSE for at least one output. Call this policy axis.

Reserve the same computation allowance as cf. The function estimate in axisgate.py checks a separate operation-count proxy. Keep the low-cost models, output selection, training steps and timing procedure unchanged.

## Evaluation

Use seeds 340 through 351. The ten synthetic families are noisy, hetero, loudblend, loudsparse, hidden, dense, noise, pairs, loudhidden and weakhidden. The last two are new. For loudhidden use the hidden-direction mechanism with noise standard deviation 0.35. For weakhidden only T4 depends on an extra hidden direction, with weight 0.35 and noise standard deviation 0.15. This gives 120 cases. Continue reporting the original four high-noise families separately. Reuse the external image only as a diagnostic.

Compare light, always, r19, cf and axis. Examine IID misses on the three hidden-direction families, overall false starts and misses, macro and per-output NRMSE, timing and the paired distribution shifts. Use the original post-selection value criterion. Separate this stage from the primary test.

To distinguish a feature change from a threshold change, cross the two probes and the two thresholds offline. For each counterfactual cell reuse the measured always or light output according to its reconstructed launch decision. No independent timing is assigned to either counterfactual policy.
