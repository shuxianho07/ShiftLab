"""Synthetic model selection. Validation chooses from a fixed, fully trained candidate pool."""

from training import MLP, targets, datasets, digest, TASKS
from heads import Direct
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import sys, os
from pathlib import Path

tasks = list(TASKS)
other = [0, 1, 2, 4, 5]
models = ["shared", "split", "linear", "quad"]
choices = ["macro_val", "trend_val", "task_val"]
forms = ["plain", "square", "pairs", "threshold", "smooth"]


def problem(seed):
    x, val, tests = datasets(np.random.default_rng([20261218, 9357, seed]))
    rng = np.random.default_rng([20261218, 9358, seed])
    init = rng.integers(2**32, size=12)
    batch = int(init[-1])
    w = np.linspace(-1, 1, 16)
    v = np.linspace(-1, 1, 15)

    def components(z):
        return np.column_stack(
            [z @ w, (z * z) @ w, (z[:, 1:] * z[:, :-1]) @ v, np.sign(z) @ w, np.sin(3 * z) @ w]
        )

    u = components(x)
    m = u.mean(0)
    s = u.std(0)

    def lab(z, j):
        c = (components(z) - m) / s
        y = targets(z)
        y[:, 3] = c[:, 0] + (c[:, j] if j else 0)
        return y

    return x, val, tests, init, batch, lab


def job(seed):
    x, val, tests, init, batch, lab = problem(seed)
    zz = {"val": val, **tests}
    rows = []
    picks = []
    audits = []
    for d, z in zz.items():
        audits.append(
            [
                seed,
                d,
                digest(x),
                digest(z),
                digest(np.sort(z, axis=0)),
                np.corrcoef(z[:, 1:].ravel(), z[:, :-1].ravel())[0, 1],
            ]
        )
    noise = np.random.default_rng(int(init[2])).normal(0, np.sqrt(2 / 16), (66, 16)).T
    y = targets(x)[:, other]
    yy = (y - y.mean(0)) / y.std(0)
    pred = {}
    npar = {}
    for name, width, steps in [("split", 53, 1244), ("linear", 66, 1225), ("quad", 65, 1231)]:
        t = MLP(16, width, 5, int(init[3]))
        t.p[0] = noise[:, :width].copy()
        t.fit(x, yy, steps, 128, batch)
        pred[name] = {d: t.predict(z) for d, z in zz.items()}
        npar[name] = sum(p.size for p in t.p)
    for j, mode in enumerate(forms):
        y = lab(x, j)
        mu = y.mean(0)
        sd = y.std(0)
        Y = (y - mu) / sd
        assert np.allclose(Y[:, other], yy)
        h = [
            MLP(16, 64, 6, int(init[0])).fit(x, Y, 1200, 128, batch),
            MLP(16, 17, 1, int(init[1])).fit(x, Y[:, 3:4], 1244, 128, batch),
            Direct(int(init[1]), 1).fit(x, Y[:, 3:4], 1225, 128, batch),
            Direct(int(init[1]), 2).fit(x, Y[:, 3:4], 1231, 128, batch),
        ]
        assert [sum(v.size for v in net.p) + npar.get(k, 0) for net, k in zip(h, models)] == [
            1478,
            1478,
            1474,
            1468,
        ]

        def errors(d):
            z = zz[d]
            ref = (lab(z, j) - mu) / sd
            out = [h[0].predict(z)]
            for k, net in zip(models[1:], h[1:]):
                a = np.empty_like(ref)
                a[:, other] = pred[k][d]
                a[:, 3] = net.predict(z)[:, 0]
                out.append(a)
            return np.sqrt(np.mean((np.stack(out) - ref[None, :, :]) ** 2, axis=1))

        ev = errors("val")
        chosen = [np.repeat(ev.mean(1).argmin(), 6), np.repeat(ev[:, 3].argmin(), 6), ev.argmin(0)]
        for k, idx in zip(choices, chosen):
            picks.append([seed, mode, k, len(set(idx)), *[models[i] for i in idx]])
        for d in zz:
            e = ev if d == "val" else errors(d)
            for name, r in zip(models + choices, [*e, *[e[z, np.arange(6)] for z in chosen]]):
                rows.append([seed, mode, d, name, *r, r.mean()])
    return rows, picks, audits


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True)
    stats = []
    picks = []
    audit = []
    with ProcessPoolExecutor(int(os.getenv("JOBS", "3"))) as pool:
        for i, (a, b, c) in enumerate(pool.map(job, range(104, 128))):
            print(i + 104, flush=True)
            stats += a
            picks += b
            audit += c
    t = pd.DataFrame(stats, columns=["seed", "form", "distribution", "model", *tasks, "macro"])
    t.to_csv(dest / "errors.csv", index=False)
    p = pd.DataFrame(picks, columns=["seed", "form", "rule", "models_used", *tasks])
    p.to_csv(dest / "picks.csv", index=False)
    pd.DataFrame(
        audit, columns="seed distribution train test sorted_columns autocorr".split()
    ).to_csv(dest / "checks.csv", index=False)
    out = []
    for (mode, d), g in t.query('distribution!="val"').groupby(["form", "distribution"]):
        z = g.pivot(index="seed", columns="model", values="macro")
        oracle = z[models].min(axis=1)
        oracle_tasks = sum(
            g.pivot(index="seed", columns="model", values=k)[models].min(axis=1) / 6 for k in tasks
        )
        for name in models + choices:
            diff = z[name] - z.shared
            out.append(
                [
                    mode,
                    d,
                    name,
                    z[name].mean(),
                    diff.mean(),
                    (diff < 0).sum(),
                    (z[name] - oracle).mean(),
                    (z[name] - oracle_tasks).mean(),
                    z[models].mean().idxmin(),
                    (z[name] - z[models].mean().min()).mean(),
                    (z[name] > oracle + 1e-10).sum(),
                ]
            )
    pd.DataFrame(
        out,
        columns="form distribution model mean delta_shared improved gap_best_stream gap_best_tasks best_fixed delta_fixed not_best_single".split(),
    ).to_csv(dest / "summary.csv", index=False)
