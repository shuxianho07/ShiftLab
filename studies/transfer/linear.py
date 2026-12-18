from training import (
    datasets,
    targets,
    TASKS,
    MLP,
    np,
    pd,
    sys,
    Path,
    ProcessPoolExecutor,
    os,
    digest,
)


class Linear(MLP):
    def __init__(self, ini):
        rng = np.random.default_rng(ini)
        self.p = [rng.normal(0, 0.25, (16, 1)), np.zeros(1)]

    def predict(self, x):
        return x @ self.p[0] + self.p[1]

    def loss_grad(self, x, y):
        err = self.predict(x) - y
        g = 2 * err / err.size
        return np.mean(err**2), [x.T @ g, g.sum(0)]


def work(seed):
    x, xv, tests = datasets(np.random.default_rng([20261218, 9357, seed]))
    rng = np.random.default_rng([20261218, 9358, seed])
    init = rng.integers(2**32, size=12)
    batch = int(init[-1])
    y = targets(x)
    mu = y.mean(0)
    sd = y.std(0)
    Y = (y - mu) / sd
    truth = {k: (targets(a) - mu) / sd for k, a in tests.items()}
    trunk = np.random.default_rng(int(init[2])).normal(0, np.sqrt(2 / 16), (66, 16)).T

    def train(m, t, n):
        return m.fit(x, Y[:, t], n, 128, batch), t

    labels = list(range(6))
    others = [0, 1, 2, 4, 5]
    models = {"full": [train(MLP(16, 64, 6, int(init[0])), labels, 1200)]}
    for name, width, n, head in [
        ("split", 53, 1244, MLP(16, 17, 1, int(init[1]))),
        ("linear", 66, 1225, Linear(int(init[1]))),
    ]:
        trunkmodel = MLP(16, width, 5, int(init[3]))
        trunkmodel.p[0] = trunk[:, :width].copy()
        models[name] = [train(trunkmodel, others, n), train(head, [3], n)]
    assert sum(p.size for m, g in models["linear"] for p in m.p) == 1474
    rows = []
    for name, group in models.items():
        for dist, a in tests.items():
            z = np.empty_like(truth[dist])
            for m, t in group:
                z[:, t] = m.predict(a)
            errs = np.sqrt(((z - truth[dist]) ** 2).mean(0))
            rows.extend([seed, dist, name, k, v] for k, v in zip(TASKS, errs))
    return rows, [seed, digest(x), digest(tests["pos80"]), digest(tests["iid"])]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "5"))) as pool:
        raw, hashes = zip(*pool.map(work, range(40, 80)))
    f = pd.DataFrame(sum(raw, []), columns="seed distribution model task nrmse".split())
    f.to_csv(out / "linear_errors.csv", index=False)
    pd.DataFrame(hashes, columns="seed train pos80 iid".split()).to_csv(
        out / "linear_audit.csv", index=False
    )
    boot = np.random.default_rng(27191).integers(40, size=(20000, 40))
    result = []
    for task in [*TASKS, "macro", "other_five"]:
        v = (
            f
            if task == "macro"
            else f[f.task != "trend"] if task == "other_five" else f[f.task == task]
        )
        for dist, z in v.groupby("distribution"):
            a = z.groupby(["seed", "model"]).nrmse.mean().unstack()
            delta = (a.linear - a.full).values
            lo, hi = np.quantile(delta[boot].mean(1), [0.025, 0.975])
            result.append(
                [
                    task,
                    dist,
                    a.full.mean(),
                    a.split.mean(),
                    a.linear.mean(),
                    delta.mean(),
                    lo,
                    hi,
                    (delta < 0).sum(),
                ]
            )
    pd.DataFrame(
        result, columns="task distribution full split linear change low high improved".split()
    ).to_csv(out / "linear_results.csv", index=False)
