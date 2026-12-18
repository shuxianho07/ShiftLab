"""Paired, resumable candidate pruning for the five synthetic labels."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os, sys
import numpy as np
import pandas as pd
from routed import problem, models, forms, other
from training import MLP
from heads import Direct

STEPS = (1200, 1244, 1225, 1231)
MAC = np.array([3200, 3086, 3134, 3119])
FIRST = np.array(STEPS) // 4


class Adam:
    """Same batches and update as benchmark.MLP.fit, with explicit continuation state."""

    def __init__(self, model, seed):
        self.model = model
        self.rng = np.random.default_rng(seed)
        self.m = [np.zeros_like(p) for p in model.p]
        self.v = [np.zeros_like(p) for p in model.p]
        self.step = 0

    def train_to(self, x, y, end):
        while self.step < end:
            self.step += 1
            t = self.step
            rows = self.rng.integers(len(x), size=128)
            _, grads = self.model.loss_grad(x[rows], y[rows])
            for j, g in enumerate(grads):
                self.m[j] = 0.9 * self.m[j] + 0.1 * g
                self.v[j] = 0.999 * self.v[j] + 0.001 * g * g
                self.model.p[j] -= (
                    0.003
                    * (self.m[j] / (1 - 0.9**t))
                    / (np.sqrt(self.v[j] / (1 - 0.999**t)) + 1e-8)
                )


def one(seed):
    x, val, tests, init, batch, lab = problem(seed)
    rows = []
    traces = []
    noise = np.random.default_rng(int(init[2])).normal(0, np.sqrt(2 / 16), (66, 16)).T
    for j, form in enumerate(forms):
        y = lab(x, j)
        mu = y.mean(0)
        sd = y.std(0)

        def scaled(z):
            return (lab(z, j) - mu) / sd

        y = scaled(x)
        v = scaled(val)
        branches = [[(Adam(MLP(16, 64, 6, int(init[0])), batch), list(range(6)))]]
        for k, width in enumerate([53, 66, 65]):
            trunk = MLP(16, width, 5, int(init[3]))
            trunk.p[0] = noise[:, :width].copy()
            model = MLP(16, 17, 1, int(init[1])) if k == 0 else Direct(int(init[1]), k)
            branches.append([(Adam(trunk, batch), other), (Adam(model, batch), [3])])

        def train(k, end):
            for learner, cols in branches[k]:
                learner.train_to(x, y[:, cols], end)

        def metric(k, z, target):
            pred = np.empty_like(target)
            for learner, cols in branches[k]:
                pred[:, cols] = learner.model.predict(z)
            return np.sqrt(np.mean((pred - target) ** 2, axis=0)).mean()

        for k, n in enumerate(FIRST):
            train(k, n)
        early = [metric(k, val, v) for k in range(4)]
        order = np.argsort(early, kind="stable")
        scores = np.zeros(4)
        winners = {}
        cost = {}
        for rank, k in enumerate(order, 1):
            train(k, STEPS[k])
            scores[k] = metric(k, val, v)
            if rank in (1, 2, 4):
                winners[rank] = min(order[:rank], key=lambda i: scores[i])
                counts = np.array([group[0][0].step for group in branches])
                cost[rank] = int(counts @ MAC) * 128
        if seed == 128 and j == 0:
            ref = MLP(16, 64, 6, int(init[0])).fit(x, y, STEPS[0], 128, batch)
            for a, b in zip(ref.p, branches[0][0][0].model.p):
                np.testing.assert_array_equal(a, b)
        for k in range(4):
            traces.append([seed, form, models[k], early[k], scores[k]])
        for d, z in tests.items():
            target = scaled(z)
            errors = [metric(k, z, target) for k in range(4)]
            for rank, k in winners.items():
                rows.append(
                    [
                        seed,
                        form,
                        d,
                        rank,
                        models[k],
                        errors[k],
                        errors[k] - errors[winners[4]],
                        cost[rank],
                        cost[rank] / cost[4],
                    ]
                )
    return rows, traces


def summarize(out):
    raw = pd.read_csv(out / "budget_errors.csv")
    v = pd.read_csv(out / "budget_validation.csv")
    assert len(raw) == 24 * 5 * 5 * 3 and len(v) == 24 * 5 * 4
    for (seed, form), scores in v.groupby(["seed", "form"]):
        scores = scores.sort_values("early", kind="stable")
        for n in [1, 2, 4]:
            take = scores.iloc[:n]
            pick = take.loc[take.final.idxmin(), "model"]
            sub = raw[(raw.seed == seed) & (raw.form == form) & (raw.finalists == n)]
            assert len(sub) == 5 and sub.chosen.eq(pick).all()
    rows = []
    idx = np.random.default_rng(64551).integers(24, size=(20000, 24))
    for (d, n), a in raw.groupby(["distribution", "finalists"]):
        z = a.groupby("seed").delta.mean().to_numpy()
        lo, hi = np.quantile(z[idx].mean(1), [0.025, 0.975])
        rows.append(
            [d, n, a.macro.mean(), z.mean(), lo, hi, a.fraction.mean(), int((a.delta == 0).sum())]
        )
    pd.DataFrame(
        rows,
        columns="distribution finalists nrmse delta low high cost_fraction identical_scores".split(),
    ).to_csv(out / "budget_summary.csv", index=False)
    raw.groupby(["form", "distribution", "finalists"])[
        ["macro", "delta", "fraction"]
    ].mean().to_csv(out / "budget_by_family.csv")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    rows = []
    traces = []
    with ProcessPoolExecutor(int(os.getenv("JOBS", "3"))) as pool:
        for n, (a, b) in enumerate(pool.map(one, range(128, 152))):
            rows += a
            traces += b
            print(n + 128, flush=True)
    pd.DataFrame(
        rows,
        columns="seed form distribution finalists chosen macro delta train_mac fraction".split(),
    ).to_csv(out / "budget_errors.csv", index=False)
    pd.DataFrame(traces, columns="seed form model early final".split()).to_csv(
        out / "budget_validation.csv", index=False
    )
    summarize(out)
