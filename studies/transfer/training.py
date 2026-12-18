"""Paired transfer experiment using the R0 MLP with explicit task gradient switches."""

from benchmark import MLP, TASKS, targets
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys, hashlib, os


class Routing(MLP):
    def loss_grad(self, x, y):
        a, b, c, d = self.p
        h = np.tanh(x @ a + b)
        error = h @ c + d - y
        g = 2 * error / error.size
        dh = ((g * self.gate) @ c.T) * (1 - h * h)
        return np.mean(error**2), [x.T @ dh, dh.sum(0), h.T @ g, g.sum(0)]


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()


def datasets(rng):
    x = rng.uniform(-1, 1, (4096, 16))
    xv = rng.uniform(-1, 1, (1024, 16))
    raw = rng.uniform(-1, 1, (4096, 16))
    sorted_x = np.sort(raw, axis=0)
    eps = rng.normal(size=raw.shape)
    arr = {"iid": raw}
    for name, rho in [("pos40", 0.4), ("pos80", 0.8), ("neg80", -0.8)]:
        z = eps.copy()
        for j in range(1, 16):
            z[:, j] = rho * z[:, j - 1] + np.sqrt(1 - rho * rho) * eps[:, j]
        a = np.empty_like(z)
        np.put_along_axis(a, np.argsort(z, axis=0), sorted_x, axis=0)
        np.testing.assert_array_equal(np.sort(a, axis=0), sorted_x)
        arr[name] = a
    arr["high80"] = arr["pos80"] * np.sqrt(3.0)
    return x, xv, arr


def job(seed):
    x, xv, tests = datasets(np.random.default_rng([20261218, 9357, seed]))
    rng = np.random.default_rng([20261218, 9358, seed])
    init = rng.integers(2**32, size=12)
    batch = int(init[-1])
    y = targets(x)
    mu = y.mean(0)
    sd = y.std(0)
    Y = (y - mu) / sd
    probes = {"validation": xv, **tests}
    truth = {k: (targets(a) - mu) / sd for k, a in probes.items()}
    audits = [
        [
            seed,
            k,
            digest(x),
            digest(xv),
            digest(a),
            digest(np.sort(a, axis=0)),
            np.corrcoef(a[:, 1:].ravel(), a[:, :-1].ravel())[0, 1],
            a.std(),
        ]
        for k, a in tests.items()
    ]
    rows = []

    def score(name, submodels):
        for k, a in probes.items():
            pred = np.empty_like(truth[k])
            seen = []
            for m, idx in submodels:
                pred[:, idx] = m.predict(a)
                seen += idx
            assert sorted(seen) == list(range(6))
            e = np.sqrt(np.mean((pred - truth[k]) ** 2, axis=0))
            rows.extend([seed, k, name, t, v] for t, v in zip(TASKS, e))

    def fit(width, idx, ini, n):
        m = MLP(16, width, len(idx), int(init[ini]))
        m.fit(x, Y[:, idx], n, 128, batch)
        return m, idx

    for mode in ["full", "trend_gradient"]:
        m = Routing(16, 64, 6, int(init[0]))
        m.gate = np.ones(6) if mode == "full" else np.eye(6)[3]
        if seed == 0 and mode == "full":
            g0 = MLP.loss_grad(m, x[:48], Y[:48])[1]
            g = m.loss_grad(x[:48], Y[:48])[1]
            for u, v in zip(g0, g):
                np.testing.assert_array_equal(u, v)
        m.fit(x, Y, 1200, 128, batch)
        score(mode, [(m, list(range(6)))])
    for task, label in [(3, "trend"), (0, "mean")]:
        for steps in [1200, 1244]:
            group = [
                fit(17, [task], 1, steps),
                fit(53, [i for i in range(6) if i != task], 2, steps),
            ]
            assert sum(p.size for m, idx in group for p in m.p) == 1478
            score("split_" + label + "_" + str(steps), group)
    score("specialists", [fit(14, [j], 3 + j, 1305) for j in range(6)])
    return rows, audits


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "5"))) as pool:
        rs = []
        ads = []
        for i, (a, b) in enumerate(pool.map(job, range(40))):
            rs.extend(a)
            ads.extend(b)
            print(i, flush=True)
    pd.DataFrame(rs, columns="seed distribution model task nrmse".split()).to_csv(
        out / "errors.csv", index=False
    )
    pd.DataFrame(
        ads, columns="seed distribution train validation test sorted_columns corr sd".split()
    ).to_csv(out / "audit.csv", index=False)
