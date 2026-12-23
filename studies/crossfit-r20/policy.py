"""Policy decisions use only validation records. No test ledger is opened here."""

from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from experiment import LABELS, NOVEL, models, forms
from budget import STEPS, MAC

BASE = Path(__file__).resolve().parent
FORWARD = np.array([1408, 1402, 1402, 1397])  # 65*(16+5)+32
FULL = int(MAC @ np.asarray(STEPS)) * 128


def learn():
    old = pd.read_csv(BASE / "calibration.csv")
    assert set(old.seed) == set(range(128, 152)) and set(old.form) == set(forms)

    def values(col):
        return old.pivot(index=["seed", "form"], columns="model", values=col)[models].values

    x = values("early")
    y = values("final")
    assert x.shape == y.shape == (120, 4) and np.isfinite(x + y).all()
    mu = x.mean(0)
    sd = x.std(0)
    intercept = y.mean(0)
    z = (x - mu) / sd
    weight = np.linalg.solve(z.T @ z + np.eye(4), z.T @ (y - intercept))
    return mu, sd, intercept, weight


def policies(q, h, f, coef):
    mu, sd, b, w = coef
    rank = lambda x: np.argsort(x, kind="stable").tolist()
    byq = rank(q)
    byh = rank(h)
    byridge = rank(((q - mu) / sd) @ w + b)
    every = list(range(4))
    # Each tuple records entrants, 50% survivors if applicable, finalists and validation passes.
    result = {}

    def choose(key, trained, measured):
        final = trained["f"]
        k = min(final, key=lambda j: f[j]) if len(final) > 1 else final[0]
        steps = np.zeros(4, dtype=int)
        for stage, div in [("q", 4), ("h", 2), ("f", 1)]:
            for j in trained.get(stage, []):
                steps[j] = STEPS[j] // div
        val = sum(FORWARD[i] * 1024 for group in measured for i in group)
        train = int(steps @ MAC) * 128
        result[key] = [
            models[k],
            "+".join(models[i] for i in sorted(final)),
            train,
            val,
            int(FORWARD[k]),
            int(int(np.argmin(f)) not in final),
            *steps,
        ]

    choose("shared", {"f": [0]}, [])
    choose("quad", {"f": [3]}, [])
    choose("pair", {"f": [0, 3]}, [[0, 3]])
    choose("quarter1", {"q": every, "f": byq[:1]}, [every])
    choose("quarter2", {"q": every, "f": byq[:2]}, [every, byq[:2]])
    choose("ridge2", {"q": every, "f": byridge[:2]}, [every, byridge[:2]])
    choose("half1", {"h": every, "f": byh[:1]}, [every])
    choose(
        "ladder",
        {"q": every, "h": byq[:2], "f": [min(byq[:2], key=lambda j: h[j])]},
        [every, byq[:2]],
    )
    choose("full", {"f": every}, [every])
    return result


def select(source, output):
    v = pd.read_csv(source / "validation.csv")
    assert (
        len(v) == 32 * 10 * 4 * 3
        and set(v.seed) == set(range(152, 184))
        and set(v.form) == set(LABELS)
    )
    coef = learn()
    output.mkdir(parents=True, exist_ok=True)
    (output / "ridge.json").write_text(
        json.dumps(
            dict(zip(["mean", "sd", "intercept", "weights"], [a.tolist() for a in coef])), indent=2
        )
        + "\n"
    )
    rows = []
    for (seed, form), s in v.groupby(["seed", "form"]):
        grid = s.pivot(index="checkpoint", columns="model", values="macro")[models]
        q, h, f = grid.loc[["q", "h", "f"]].values
        for name, row in policies(q, h, f, coef).items():
            rows.append([seed, form, "heldout" if form in NOVEL else "familiar", name, *row])
    z = pd.DataFrame(
        rows,
        columns="seed form pool policy chosen finalists train_mac validation_mac inference_mac missed shared_steps split_steps linear_steps quad_steps".split(),
    )
    z["training_fraction"] = z.train_mac / FULL
    z["including_validation"] = (z.train_mac + z.validation_mac) / (FULL + 1024 * FORWARD.sum())
    assert z.training_fraction.le(1).all() and z.training_fraction.gt(0).all()
    z.to_csv(output / "decisions.csv", index=False)
    print("validation-only decisions", len(z), "full budget", FULL)


if __name__ == "__main__":
    select(*map(Path, sys.argv[1:]))
