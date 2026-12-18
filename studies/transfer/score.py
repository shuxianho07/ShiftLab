from pathlib import Path
import numpy as np, pandas as pd, sys
from benchmark import TASKS


def score(out):
    d = pd.read_csv(out / "errors.csv")
    agg = d.groupby(["seed", "distribution", "model"]).nrmse.mean().reset_index()
    extra = (
        d[d.task != "trend"].groupby(["seed", "distribution", "model"]).nrmse.mean().reset_index()
    )
    u = pd.concat([d, agg.assign(task="macro"), extra.assign(task="other_five")])
    choices = [
        ("full", "trend_gradient"),
        ("split_trend_1200", "full"),
        ("split_trend_1244", "full"),
        ("split_mean_1244", "full"),
        ("split_trend_1244", "split_mean_1244"),
        ("specialists", "full"),
        ("specialists", "split_trend_1244"),
    ]
    idx = np.random.default_rng(6614).integers(40, size=(20000, 40))
    summary = []
    for (dist, task), sub in u.groupby(["distribution", "task"]):
        a = sub.pivot(index="seed", columns="model", values="nrmse")
        for m1, m2 in choices:
            delta = (a[m1] - a[m2]).to_numpy()
            primary = dist == "pos80" and (
                (m1 == "full" and task == "trend")
                or (m1 == "split_trend_1244" and task in ["macro", "trend"] and m2 == "full")
            )
            alpha = 0.01666 if primary else 0.05
            low, high = np.quantile(np.mean(delta[idx], axis=1), [alpha / 2, 1 - alpha / 2])
            summary.append(
                [
                    dist,
                    task,
                    m1,
                    m2,
                    primary,
                    a[m1].mean(),
                    a[m2].mean(),
                    delta.mean(),
                    low,
                    high,
                    (delta > 0).sum(),
                    (delta < 0).sum(),
                ]
            )
    pd.DataFrame(
        summary,
        columns="distribution task left right primary left_avg right_avg diff low high positive negative".split(),
    ).to_csv(out / "contrasts.csv", index=False)
    u.groupby(["distribution", "task", "model"]).nrmse.mean().unstack().to_csv(out / "means.csv")
    rows = []
    for name, parts, steps in [
        ("full / gradient", [(64, 6)], 1200),
        ("split equal steps", [(17, 1), (53, 5)], 1200),
        ("split matched", [(17, 1), (53, 5)], 1244),
        ("specialists", [(14, 1)] * 6, 1305),
    ]:
        params = sum((16 + 1 + n) * w + n for w, n in parts)
        mac = sum((2 * 16 + 3 * n) * w for w, n in parts) * steps * 128
        rows.append(
            [
                name,
                params,
                steps,
                sum((16 + n) * w for w, n in parts),
                mac,
                mac / (3200 * 1200 * 128) - 1,
            ]
        )
    pd.DataFrame(
        rows, columns="group parameters steps forward_mac train_mac relative_gap".split()
    ).to_csv(out / "budget.csv", index=False)


if __name__ == "__main__":
    score(Path(sys.argv[1]))
