from training import datasets, targets, TASKS, MLP, digest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, sys, os

ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0)
SEEDS = range(80, 104)
others = [0, 1, 2, 4, 5]
from heads import Direct


def work(seed):
    x, _, tests = datasets(np.random.default_rng([20261218, 9357, seed]))
    rng = np.random.default_rng([20261218, 9358, seed])
    init = rng.integers(2**32, size=12)
    batch = int(init[-1])
    time = np.linspace(-1, 1, 16)

    def comps(a):
        return np.column_stack([a @ time / (time @ time), (a * a) @ time / (time @ time)])

    c = comps(x)
    cm = c.mean(0)
    cs = c.std(0)
    c = (c - cm) / cs

    def labels(a, alpha):
        y = targets(a)
        cc = (comps(a) - cm) / cs
        y[:, 3] = cc[:, 0] + alpha * cc[:, 1]
        return y

    y = targets(x)
    other_y = (y[:, others] - y[:, others].mean(0)) / y[:, others].std(0)
    trunk = np.random.default_rng(int(init[2])).normal(0, np.sqrt(2 / 16), (66, 16)).T
    trunks = {}
    settings = [("split", 53, 1244), ("linear", 66, 1225), ("quadratic", 65, 1231)]
    for name, w, n in settings:
        m = MLP(16, w, 5, int(init[3]))
        m.p[0] = trunk[:, :w].copy()
        m.fit(x, other_y, n, 128, batch)
        trunks[name] = m
    rows = []
    oracle = []
    for alpha in ALPHAS:
        y = labels(x, alpha)
        mu = y.mean(0)
        sd = y.std(0)
        Y = (y - mu) / sd
        assert np.allclose(Y[:, others], other_y)
        full = MLP(16, 64, 6, int(init[0])).fit(x, Y, 1200, 128, batch)
        heads = {
            "split": MLP(16, 17, 1, int(init[1])).fit(x, Y[:, 3:4], 1244, 128, batch),
            "linear": Direct(int(init[1]), 1).fit(x, Y[:, 3:4], 1225, 128, batch),
            "quadratic": Direct(int(init[1]), 2).fit(x, Y[:, 3:4], 1231, 128, batch),
        }
        assert [sum(p.size for p in full.p)] + [
            sum(p.size for p in trunks[k].p + heads[k].p) for k in heads
        ] == [1478, 1478, 1474, 1468]
        beta = {
            d: np.linalg.lstsq(
                np.column_stack([heads[d].feat(x), np.ones(len(x))]), Y[:, 3], rcond=None
            )[0]
            for d in ("linear", "quadratic")
        }
        for dist, a in tests.items():
            truth = (labels(a, alpha) - mu) / sd
            preds = {"full": full.predict(a)}
            for k in heads:
                z = np.empty_like(truth)
                z[:, others] = trunks[k].predict(a)
                z[:, 3] = heads[k].predict(a)[:, 0]
                preds[k] = z
            for k, z in preds.items():
                rows.extend(
                    [seed, alpha, dist, k, t, e]
                    for t, e in zip(TASKS, np.sqrt(np.mean((z - truth) ** 2, 0)))
                )
            for d, b in beta.items():
                pred = np.column_stack([heads[d].feat(a), np.ones(len(a))]) @ b
                oracle.append([seed, alpha, dist, d, np.sqrt(np.mean((pred - truth[:, 3]) ** 2))])
    audit = [
        [
            seed,
            k,
            digest(x),
            digest(a),
            digest(np.sort(a, axis=0)),
            np.corrcoef(a[:, 1:].ravel(), a[:, :-1].ravel())[0, 1],
            np.corrcoef(c.T)[0, 1],
        ]
        for k, a in tests.items()
    ]
    return rows, oracle, audit


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    raw = []
    ors = []
    aud = []
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "4"))) as pool:
        for i, (a, b, c) in enumerate(pool.map(work, SEEDS)):
            raw.extend(a)
            ors.extend(b)
            aud.extend(c)
            print(i + 1, flush=True)
    f = pd.DataFrame(raw, columns="seed alpha distribution model task nrmse".split())
    f.to_csv(out / "errors.csv", index=False)
    pd.DataFrame(ors, columns="seed alpha distribution model nrmse".split()).to_csv(
        out / "oracle.csv", index=False
    )
    pd.DataFrame(
        aud, columns="seed distribution train test sorted_columns corr train_component_corr".split()
    ).to_csv(out / "audit.csv", index=False)
    boot = np.random.default_rng(27192).integers(len(SEEDS), size=(20000, len(SEEDS)))
    res = []
    for task in [*TASKS, "macro", "other_five"]:
        v = (
            f
            if task == "macro"
            else f[f.task != "trend"] if task == "other_five" else f[f.task == task]
        )
        for (alpha, dist), g in v.groupby(["alpha", "distribution"]):
            a = g.groupby(["seed", "model"]).nrmse.mean().unstack()
            for k in ["split", "linear", "quadratic"]:
                delta = (a[k] - a.full).values
                lo, hi = np.quantile(delta[boot].mean(1), [0.025, 0.975])
                res.append(
                    [
                        task,
                        alpha,
                        dist,
                        k,
                        a.full.mean(),
                        a[k].mean(),
                        delta.mean(),
                        lo,
                        hi,
                        (delta < 0).sum(),
                    ]
                )
    pd.DataFrame(
        res, columns="task alpha distribution model full nrmse change low high improved".split()
    ).to_csv(out / "summary.csv", index=False)
