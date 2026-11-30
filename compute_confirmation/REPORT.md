# ShiftLab: compute-matched confirmation

**The IID crossover replicated on fresh synthetic draws.** Under roughly matched parameter counts and dense-operation budgets, the shared six-task model was worse at 256 training windows and better at 4,096. This does not establish a universal benefit from sharing, or performance on real financial data.

## Primary and sample-size comparisons

The gain is specialist minus shared task-average normalized RMSE, so positive values favor sharing. Intervals are paired percentile bootstrap intervals over ten independent paired seeds (20,000 resamples), not guarantees of generalization across settings.

| Training windows | Shared NRMSE | Matched specialists NRMSE | Gain | 95% paired interval | Seeds favoring shared |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.53006 | 0.50524 | −0.02483 | [−0.02800, −0.02198] | 0/10 |
| 1,024 | 0.45859 | 0.44669 | −0.01191 | [−0.01882, −0.00525] | 2/10 |
| 4,096 (primary) | 0.40408 | 0.41431 | +0.01024 | [+0.00225, +0.01753] | 8/10 |

At 4,096 windows the shared model's IID NRMSE was about 2.5% lower. The 4,096-minus-256 paired change in gain was +0.03506 (95% interval [+0.02647, +0.04262], 10/10 positive). The equal-step specialists also showed the crossover on these fresh draws; their 4,096-window gain was +0.01617, versus +0.01024 when their dense-operation budget was matched. Matching thus narrowed the observed edge in this comparison.

## Distribution shift and task-level differences

At 4,096 windows, descriptively, the mean gain was +0.08643 under larger scale, +0.03214 under clipped heavy tails, and +0.00882 under correlated inputs. The paired interval under correlation crossed zero [−0.02038, +0.03549]. These are secondary outcomes with no multiple-comparison adjustment.

| 4,096-window per-task gain | Mean | Volatility | Max drawdown | Trend | Positive fraction | Tail loss |
|---|---:|---:|---:|---:|---:|---:|
| IID | −0.0182 | +0.0958 | −0.0325 | −0.0382 | −0.0038 | +0.0583 |
| Larger scale | −0.0145 | +0.3739 | −0.0106 | −0.1527 | −0.0402 | +0.3627 |
| Clipped heavy tail | −0.0226 | +0.2002 | +0.0020 | −0.1049 | −0.0107 | +0.1289 |
| Correlated | +0.1903 | −0.0949 | +0.1776 | −0.2181 | +0.0175 | −0.0195 |

The primary average advantage comes from volatility and tail loss; four of six IID tasks had lower error with specialists. The original ridge reference was the strongest IID method at 256 windows in this run.

## Budget and scope

| Model | Total parameters | Steps per model | Training MACs | Validation MACs | Median observed family fit (s) |
|---|---:|---:|---:|---:|---:|
| Shared | 1,478 | 1,200 | 491,520,000 | 34,603,008 | 0.229 |
| Parameter- and compute-matched specialists | 1,518 | 1,305 | 491,097,600 | 35,094,528 | 0.853 |
| Full-width compute-matched specialists | 6,918 | 213 | 366,428,160 | 160,432,128 | 0.289 |
| Parameter-matched, equal-step specialists | 1,518 | 1,200 | 451,584,000 | 35,094,528 | 0.797 |

The primary budgets differ by about 0.013% in summed train and validation matrix multiply-accumulates. The 24 validation checks are matched **per model**. Adam updates, nonlinearities, memory and Python overhead are not in the MAC proxy. Timings are descriptive for sequential fits in this environment, not a controlled wall-clock match or a speed benchmark. The data are novel draws from the same synthetic generators, not a new independent family of realistic shift mechanisms. The result applies to these tasks, models, and budgets.

## Reproduce
See the [protocol fixed before evaluation](../COMPUTE_MATCHED_PLAN.md). From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest discover -v
OPENBLAS_NUM_THREADS=1 python confirm_compute.py --output compute_confirmation_rerun
```

The checked-in `metrics.csv`, `paired.csv`, `summary.csv`, `budgets.json`, `split_hashes.json`, and `config.json` are the full evaluation record. `environment.json` records the run environment; timing values will vary on reruns.
