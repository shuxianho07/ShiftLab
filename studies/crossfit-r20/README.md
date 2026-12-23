# ShiftLab R20 | When is a neural network worth training?

**Cross-fitting helped separate predictable errors from noise.** On 64 prespecified high-noise cases, a residual test avoided all 32 false starts and recovered all 17 missed launches of the step-matched R19 policy. Average selection time fell from 148.00 to 102.33 ms. Across all 192 cases it took 10.01 ms longer than R19, and the interval for the difference in mean error included zero.

A follow-up on 120 fresh synthetic cases tested a second direction learned from the inputs. It reduced costly misses on hidden signals, but still missed six worthwhile launches. Evidence on real data is limited to one external image.

[Primary protocol](PLAN.md) | [Follow-up protocol](FOLLOWUP.md) | [Reproduction guide](REPRODUCE.md) | [Release provenance](PROVENANCE.md) | [Offline HTML report](report.html)

## 1. What the screen measures

A large residual can come from an omitted interaction or from noise. The primary policy asks whether a model fitted on three validation folds can predict the signed residuals of the fourth. It tests each output separately, so a useful signal in one output can trigger training for the entire group.

All low-cost predictors are fitted on the training set. Within validation set A, each fold selects its baseline on the other three folds. A ridge regression uses six linear scores and nonlinear combinations of those scores to predict the residual. Start training if any output improves on at least three folds, reduces pooled squared error by at least 2.5%, and reduces normalized root mean squared error (NRMSE) by at least 0.005. Keep the earlier random-feature trigger. The correction is used only to decide whether to train.

After a launch, adopt a network output only if it beats its low-cost alternative by at least 0.02 and 5% on A, and by at least 0.01 on B. Neither B nor the test data enter the launch rule. Each error is normalized by the training target's standard deviation. Lower values are better.

| High-noise family | Worth training out of 16 | R19 launches | Cross-fit launches | Mean time in ms, R19 to cross-fit | Mean NRMSE, R19 to cross-fit |
|---|---:|---:|---:|---:|---:|
| One saturating direction | 0 | 16 | 0 | 197.15 to 8.63 | 0.40883 to 0.40883 |
| Input-dependent noise | 0 | 16 | 0 | 205.72 to 8.63 | 0.43531 to 0.43531 |
| Two directions per output | 16 | 13 | 16 | 160.87 to 197.59 | 0.39601 to 0.36659 |
| Two directions in T4 alone | 16 | 2 | 16 | 28.28 to 194.48 | 0.36483 to 0.34293 |

The largest out-of-fold reductions in residual squared error for the first two families were 1.81% and 1.70%. In the last family the strongest output improved by at least 25.93% in every seed. T4 test error fell from 0.52176 to 0.39039. The other five outputs were unchanged.

For this high-noise subset the paired mean error difference was -0.01283 with a 95% interval of [-0.02099, -0.00563]. Time fell by 45.67 ms per case, with a paired interval of 30.92 to 61.54 ms saved. Mean NRMSE matched always training at 0.38842.

## 2. Primary comparison across 192 synthetic cases

Twelve mechanisms share 16 new seeds, 300 through 315. Eight mechanisms were used previously and four are new. Each case contains 2,048 training examples, 512 examples each for A and B, and 2,048 IID test examples. The matched policies use 1,100 training steps on launch. The original R19 reference uses 1,134. Decisions were sealed before test scoring.

| Policy | Launches | Hits out of 100 | False starts out of 92 | Misses | Mean wall time, ms | Mean NRMSE |
|---|---:|---:|---:|---:|---:|---:|
| Low-cost only | 0 | 0 | 0 | 100 | 5.93 | 0.38543 |
| Matched R19 | 101 | 69 | 32 | 31 | 107.33 | 0.26351 |
| Cross-fit | 108 | 96 | 12 | 4 | 117.34 | 0.26101 |
| Always train | 192 | 100 | 92 | 0 | 200.05 | 0.25539 |
| Original R19 | 101 | - | - | - | 111.06 | 0.26262 |

**Worthwhile training is a retrospective label.** Compare the matched always-train and low-cost policies on test data. Require at least 0.01 mean improvement or at least 0.05 improvement on one output. Also require mean deterioration of at most 0.01 and worst-output deterioration of at most 0.05. A false start can still use a network output. Of 12 primary cross-fit false starts, only one used no network outputs. All 12 occurred on the low-noise single-direction family.

| IID policy | T1 | T2 | T3 | T4 | T5 | T6 |
|---|---:|---:|---:|---:|---:|---:|
| Matched R19 | 0.25870 | 0.25474 | 0.25435 | 0.29620 | 0.25906 | 0.25799 |
| Cross-fit | 0.26187 | 0.25900 | 0.25699 | 0.26772 | 0.26042 | 0.26005 |
| Always train | 0.25538 | 0.25136 | 0.25152 | 0.26258 | 0.25645 | 0.25506 |

**T4 accounted for the average improvement.** The other five errors rose slightly. The mean difference from matched R19 was -0.00250 with a paired 95% interval of [-0.00846, 0.00381]. T4 improved by 0.02847 with an interval of 0.01560 to 0.04085. Intervals use 5,000 bootstrap samples of whole seeds. Only 16 seed groups contribute, so the intervals do not measure variation across data sources.

Screening averaged 2.54 ms within the 117.34 ms total. Relative to always training, the policy used 41.3% less wall time at an NRMSE cost of 0.00562. Estimated computation averaged 14.91% of the full candidate pool and peaked at 24.998%. The operation count is a proxy. Wall times include fitting, screening and validation on one BLAS thread. Data generation and final test scoring are excluded.

[Primary comparison by output](comparison.csv) | [Per-seed results](results/per_seed.csv) | [Paired intervals](results/paired.csv)

## 3. Where the primary policy failed

**Hidden directions.** When other outputs did not expose a second latent direction, the policy missed seeds 307, 311, 312 and 313. Family NRMSE went from 0.08364 for matched R19 to 0.15106 for cross-fitting. The largest single-case loss was 0.32093 at seed 312. The six linear scores can hide structure the network learns from the raw inputs.

**External grayscale interpolation.** Training and validation used a previously observed source image. The external image supplied 4,800 disjoint test blocks. The second output cleared the screen with a 0.0086 NRMSE gain and a 4.52% reduction in squared error across held-out folds. All 16 initializations ultimately selected linear predictions for every output. Mean test NRMSE stayed at 0.13684 while wall time rose from 8.26 to 206.62 ms. This is one external task with repeated initializations.

**Distribution shifts.** After changing input dependence while matching the column marginals, mean errors were 0.27161 for matched R19, 0.26868 for cross-fitting and 0.26254 for always training. Increasing the input scale by the square root of three as well yielded 0.49636, 0.48419 and 0.47395 respectively. Both checks reuse the same underlying draws.

## 4. Follow-up on fresh synthetic draws

**This design was developed after the primary failures.** Seeds 340 through 351 cover ten mechanisms. Two new families add a noisy hidden direction or a weak hidden direction in T4 alone. The directional probe projects out the fitted linear direction, estimates a new direction from the residual-weighted second moment of the remaining inputs, and predicts residuals using both scores. It also requires a pooled error drop of at least 0.02 and 5%, with improvement on three or more folds.

| Policy | Hits out of 74 | False starts out of 46 | Misses | Mean wall time, ms | Mean probe time, ms | Mean NRMSE |
|---|---:|---:|---:|---:|---:|---:|
| Low-cost only | 0 | 0 | 74 | 7.33 | 0 | 0.47415 |
| Matched R19 | 60 | 24 | 14 | 176.02 | 0 | 0.34917 |
| Cross-fit | 50 | 10 | 24 | 137.88 | 3.41 | 0.37079 |
| Directional probe | 68 | 0 | 6 | 153.21 | 11.73 | 0.34414 |
| Always train | 74 | 46 | 0 | 254.35 | 0 | 0.34292 |

| Follow-up IID policy | T1 | T2 | T3 | T4 | T5 | T6 |
|---|---:|---:|---:|---:|---:|---:|
| Matched R19 | 0.34847 | 0.34315 | 0.34399 | 0.37247 | 0.34406 | 0.34286 |
| Cross-fit | 0.36831 | 0.36763 | 0.36530 | 0.39275 | 0.36898 | 0.36175 |
| Directional probe | 0.34470 | 0.33974 | 0.34049 | 0.36142 | 0.33978 | 0.33871 |
| Always train | 0.34376 | 0.33903 | 0.33939 | 0.35710 | 0.33953 | 0.33871 |

The directional policy saved 22.81 ms per case versus matched R19, with a paired 95% interval of 10.50 to 35.31 ms saved. Mean error fell by 0.00503 with an interval of 0.00120 to 0.00949. Against always training it saved 39.8% of time with 0.00122 higher error. Different sample mixes and background load limit comparisons of times across stages.

**Which change mattered?** Raising the threshold alone reduced false starts from ten to zero but increased misses from 24 to 35. Changing the probe alone yielded seven false starts and five misses. The two changes together yielded zero false starts and six misses. The two single-change policies were reconstructed offline from matching branches and have no separate timing.

**A harder noise test.** On 48 fresh cases from the original four high-noise families, both cross-fit policies made zero false starts and zero misses. With an additional hidden direction and high noise, the original cross-fit policy missed 11 of 12, while the directional probe missed none. Error fell from 0.48160 to 0.37429. Across the three hidden-direction families matched R19 missed one case and the directional probe missed four. The directional policy took 241.18 ms versus 240.05 ms for always training on that subset.

**Remaining misses.** Four of the six misses involved weak hidden structure in T4. That family's T4 error was 0.24606 versus 0.20501 for always training. The worst individual T4 gap was 0.14375. Two other misses involved low-noise single directions. The directional policy missed eight cases under the dependence shift and eleven under the combined shift. Rechecking the same image avoided training, but still cost 22.28 ms versus 9.85 ms for matched R19. That recheck adds no new real-world evidence.

**Next experiment.** Test the directional policy on new real tasks. Reserve a short pilot for borderline single-output signals and fix time and false-start limits before scoring. Keep an always-train reference. The current results do not establish a universal threshold.

The two stages cover 1,700 decisions, 4,820 test entries and 10,320 fold-output checks. A separate least-squares implementation reproduced the fold statistics to within 7e-13 in absolute value.

[Follow-up comparison by output](extra.csv) | [Threshold ablation](followresults/ablation.csv) | [Per-seed results](followresults/per_seed.csv) | [Paired intervals](followresults/paired.csv)
