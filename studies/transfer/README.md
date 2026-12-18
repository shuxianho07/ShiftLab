# When should trend have its own model?

This study uses the six functions and tanh network in the repository's benchmark. A shared network can improve the average while hurting the trend task. Separating trend helps most when the head matches the label. Validation can adapt the choice, at an extra training cost.

## Experiments

Every seed uses 4,096 synthetic training windows, an independent 1,024-window validation set, and 4,096 rows per test distribution. Training and validation are IID. The IID, pos40, pos80 and neg80 test sets contain the **same sorted values in every input column**. A Gaussian AR(1) rank transformation changes dependence. The names describe latent correlations. The additional high80 test multiplies pos80 by √3 and changes both scale and dependence relative to IID.

The outcome is the mean across six task RMSEs, each divided by the training standard deviation of its target. Lower is better. All decisions precede test scoring. These labels are deterministic functions of synthetic inputs. Exact formulas remain available, so small approximation errors have no direct implication for return prediction.

| Seeds | Question | Result on pos80 |
|---|---|---|
| 0–39 | Does sharing help every task? | Isolating the trend model lowers its error from 0.28060 to 0.21864. The macro change is +0.00896 with a paired 95% interval of [−0.00474, +0.02220]. |
| 40–79 | Does a direct linear head help? | Macro error falls from 0.76881 to 0.70637. The label here is exactly linear. |
| 80–103 | What happens when the label changes? | Adding a standardized squared-input trend with coefficient 0.5 makes the linear head 0.03068 worse than sharing. A head with squares improves on sharing by 0.08749. |
| 104–127 | Can IID validation pick the head? | Selecting one model by validation macro error scores 0.75006 versus 0.79246 for the shared model. Separate choices per task score 0.74570. Their incremental difference has a paired interval of [−0.00948, +0.00049] and can require multiple models at inference. |
| 128–151 | Can early elimination save training? | Retaining two candidates after a quarter of training saves 37.5% of counted training operations but raises macro error by 0.01826. |

The first block also removes non-trend gradients to the trunk while allowing their output weights to train. This is a mechanism check. Results from different seed blocks or label definitions are not paired with each other.

## Candidate selection and compute

The last two blocks test five families. Plain uses linear trend. The others add a standardized trend of squared inputs, adjacent products, signs or a sine transform. Every candidate has 1,468–1,478 parameters. The shared model has width 64. The split model uses widths 53 and 17. Direct linear and quadratic heads pair with widths 66 and 65 for the remaining five tasks. Individual training budgets are matched to within 0.03% in dense multiply-accumulates (MACs).

The [budget design](BUDGET_PLAN.md) ranks four candidates using validation data, then resumes the leading one or two with the original Adam moments and batch stream. The run finishes every model to measure the full-pool counterfactual. We count the work a pruning policy would perform, including partial training of eliminated models. The percentages exclude validation, activations, feature construction and optimizer arithmetic. They do not measure wall time. The full pool costs 1,965,775,744 training MACs per seed and family, about four single-model fits.

| Finalists | Mean training MAC fraction | pos80 | Difference from full pool | Paired 95% interval |
|---:|---:|---:|---:|---:|
| 1 | 43.73% | 0.78676 | +0.02330 | [+0.01572, +0.03135] |
| 2 | 62.49% | 0.78172 | +0.01826 | [+0.01168, +0.02519] |
| 4 | 100% | 0.76346 | 0 | reference |

The two-finalist penalty is largest for plain trend (+0.06017) and zero for the square family. Averaging hides this difference. The two-finalist mean error increases on all five distributions. The last two blocks average families within each seed and resample 24 paired seeds 20,000 times. Intervals describe seed variation under this generator and are unadjusted for multiple comparisons.

## Reproduction

Use Python 3.12 from the repository root. Supply a new output directory. The scripts set numerical libraries to one thread per worker. The benchmark code and its existing results are untouched.

```bash
python3 -m pip install -r studies/transfer/requirements.txt
JOBS=3 bash studies/transfer/run.sh /tmp/shiftlab-transfer-run
python3 -m unittest
```

The run checks marginal identity, target scaling, model routing, continuation, cost accounting and paired summaries. It stores per-seed errors, choices and diagnostics in the requested directory. The [five compact reference tables](results/) cover direct heads, misspecification, validation routing and candidate budgets. To verify an existing run independently of training, use the command below.

```bash
python3 studies/transfer/verify.py /tmp/shiftlab-transfer-run
```
