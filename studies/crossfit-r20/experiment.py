"""Record validation checkpoints and a separate final test ledger. No policy uses test inputs."""

from pathlib import Path
import sys, csv, json, time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "transfer"))
from budget import Adam, STEPS
from routed import problem, forms, other, models
from heads import Direct
from training import MLP, digest, targets

NOVEL = ["lag3", "maxjump", "run", "rangegap", "absgap"]
LABELS = forms + NOVEL
CHECKPOINTS = ("q", "h", "f")
DISTS = ["iid", "pos40", "pos80", "neg80", "high80"]


def new_labels(a):
    first = a[:, :8]
    second = a[:, 8:]
    return np.column_stack(
        [
            (a[:, :-3] * a[:, 3:]) @ np.linspace(-1, 1, 13),
            np.abs(np.diff(a, axis=1)).max(1),
            ((a[:, 1:] > 0.25) & (a[:, :-1] > 0.25)).sum(1),
            np.ptp(second, axis=1) - np.ptp(first, axis=1),
            np.abs(second).mean(1) - np.abs(first).mean(1),
        ]
    )


def checkpoints(net, x, y, step, batch, inputs, check):
    a = Adam(net, batch)
    ref = [p.copy() for p in net.p]
    for name, n in zip(CHECKPOINTS, (step // 4, step // 2, step)):
        a.train_to(x, y, n)
        yield (name, net.predict(inputs["val"]))
    if check:
        from copy import deepcopy

        b = deepcopy(net)
        b.p = ref
        b.fit(x, y, step, 128, batch)
        for i, p in enumerate(net.p):
            np.testing.assert_array_equal(p, b.p[i])
    for d in DISTS:
        yield d, net.predict(inputs[d])


def record(seed, validation, test, audits):
    x, val, tests, init, batch, label = problem(seed)
    inputs = {"val": val, **tests}
    assert len({digest(t) for t in [x, *inputs.values()]}) == 7
    for d, z in inputs.items():
        audits.writerow(
            [
                seed,
                d,
                digest(x),
                digest(z),
                digest(np.sort(z, axis=0)),
                np.corrcoef(z[:, 1:].ravel(), z[:, :-1].ravel())[0, 1],
            ]
        )
    uniform = targets(x)[:, other]
    scaled = (uniform - uniform.mean(0)) / uniform.std(0)
    noise = np.random.default_rng(int(init[2])).normal(0, np.sqrt(2 / 16), (66, 16)).T
    trunks = {}
    # The other five tasks never change. Reuse exact trajectories within a seed only.
    for k, w in enumerate([53, 66, 65], 1):
        model = MLP(16, w, 5, int(init[3]))
        model.p[0] = noise[:, :w].copy()
        trunks[k] = dict(checkpoints(model, x, scaled, STEPS[k], batch, inputs, seed == 152))
    raw = {"train": x, **inputs}
    novel = {d: new_labels(z) for d, z in raw.items()}
    for j, form in enumerate(LABELS):
        y = {}
        for d, z in raw.items():
            if j < len(forms):
                y[d] = label(z, j)
            else:
                y[d] = targets(z)
                y[d][:, 3] = novel[d][:, j - len(forms)]
        mu, sd = y["train"].mean(0), y["train"].std(0)
        assert sd.min() > 1e-8
        truth = {d: (a - mu) / sd for d, a in y.items()}
        train = truth["train"]
        np.testing.assert_allclose(train[:, other], scaled, atol=1e-12)
        nets = [
            MLP(16, 64, 6, int(init[0])),
            MLP(16, 17, 1, int(init[1])),
            Direct(int(init[1]), 1),
            Direct(int(init[1]), 2),
        ]
        for k, net in enumerate(nets):
            cols = list(range(6)) if k == 0 else [3]
            traj = checkpoints(
                net, x, train[:, cols], STEPS[k], batch, inputs, seed == 152 and j in (0, 5)
            )
            for tag, h in traj:
                isval = tag in CHECKPOINTS
                expected = truth["val" if isval else tag]
                prediction = np.empty_like(expected)
                prediction[:, cols] = h
                if k:
                    prediction[:, other] = trunks[k][tag]
                e = np.sqrt(np.mean((expected - prediction) ** 2, axis=0))
                assert np.isfinite(e).all()
                (validation if isval else test).writerow([seed, form, models[k], tag, *e, e.mean()])


def main(dest):
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "validation.csv").open("w") as vf, (dest / "test.csv").open("w") as tf, (
        dest / "matrices.csv"
    ).open("w") as af:
        v, t, a = (csv.writer(f, lineterminator="\n") for f in (vf, tf, af))
        for obj, name in ((v, "checkpoint"), (t, "distribution")):
            obj.writerow(
                [
                    "seed",
                    "form",
                    "model",
                    name,
                    "mean",
                    "volatility",
                    "drawdown",
                    "target",
                    "positive",
                    "tail",
                    "macro",
                ]
            )
        a.writerow(["seed", "split", "train_digest", "digest", "sorted_digest", "rho"])
        for seed in range(152, 184):
            tic = time.monotonic()
            record(seed, v, t, a)
            vf.flush()
            tf.flush()
            af.flush()
            print(seed, round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
