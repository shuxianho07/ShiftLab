from pathlib import Path
import numpy as np, pandas as pd, sys

root = Path(sys.argv[1])
e = pd.read_csv(root / "errors.csv")
p = pd.read_csv(root / "picks.csv")
checks = pd.read_csv(root / "checks.csv")
tasks = list(e.columns[4:-1])
assert tasks[3] == "trend" and len(tasks) == 6
models = ["shared", "split", "linear", "quad"]
rules = ["macro_val", "trend_val", "task_val"]
assert len(e) == 24 * 5 * 6 * 7 and len(p) == 24 * 5 * 3 and len(checks) == 24 * 6
assert e.groupby(["seed", "form", "distribution"]).model.nunique().eq(7).all()
assert not e.isna().any().any() and np.isfinite(e.macro).all()
np.testing.assert_allclose(e.macro, e[tasks].mean(axis=1))
assert checks.groupby("seed").train.nunique().eq(1).all()
assert (
    checks.query('distribution in ("pos80","pos40","neg80","iid")')
    .groupby("seed")
    .sorted_columns.nunique()
    .eq(1)
    .all()
)
assert checks.query('distribution=="val"').test.nunique() == 24
assert set(checks.query('distribution=="val"').test).isdisjoint(
    checks.query('distribution!="val"').test
)
cnt = 0
for (seed, form), u in e.groupby(["seed", "form"]):
    g = u[u.distribution == "val"].set_index("model").loc[models]
    q = p[(p.seed == seed) & (p.form == form)].set_index("rule")
    rule = [6 * [g.macro.idxmin()], 6 * [g.trend.idxmin()], list(g[tasks].idxmin())]
    for name, tags in zip(rules, rule):
        assert list(q.loc[name, tasks]) == tags and q.loc[name, "models_used"] == len(set(tags))
    for dist, y in u.groupby("distribution"):
        y = y.set_index("model")
        for name, tags in zip(rules, rule):
            for k, r in zip(tasks, tags):
                assert y.at[name, k] == y.at[r, k]
                cnt += 1
print(
    "Verified",
    cnt,
    "per-task choices, including validation. Exactly equal empirical marginals on iid,pos40,pos80,neg80.",
)
rng = np.random.default_rng(229617)
boot = rng.integers(0, 24, (10000, 24))
out = []
for (d, k), g in e.query('distribution!="val"').groupby(["distribution", "form"]):
    z = g.pivot(index="seed", columns="model", values="macro")
    for model in rules:
        for reference in ["shared", "quad", "macro_val"]:
            if model == reference:
                continue
            diff = (z[model] - z[reference]).to_numpy()
            low, high = np.quantile(diff[boot].mean(1), [0.025, 0.975])
            out.append(
                [
                    d,
                    k,
                    model,
                    reference,
                    diff.mean(),
                    low,
                    high,
                    (diff < -1e-10).sum(),
                    (diff > 1e-10).sum(),
                ]
            )
pd.DataFrame(
    out, columns="distribution form model reference mean_diff low high wins losses".split()
).to_csv(root / "paired.csv", index=False)
t = p.groupby(["form", "rule", "trend"]).size().unstack(fill_value=0)
t["mean_models"] = p.groupby(["form", "rule"]).models_used.mean()
t.to_csv(root / "frequency.csv")
print(t)
print(e.query("distribution=='pos80'").groupby("model").macro.mean())
