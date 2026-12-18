"""Paired seed bootstrap: average forms within seed before resampling."""

import pandas as pd, numpy as np
from pathlib import Path
import sys

p = Path(sys.argv[1])
t = pd.read_csv(p / "errors.csv").query('distribution!="val"')
ix = np.random.default_rng(87152).integers(24, size=(20000, 24))
out = []
for dist, g in t.groupby("distribution"):
    x = g.groupby(["seed", "model"]).macro.mean().unstack()
    assert len(x) == 24
    for name, base in [
        ("macro_val", "shared"),
        ("macro_val", "quad"),
        ("task_val", "macro_val"),
        ("trend_val", "macro_val"),
    ]:
        y = (x[name] - x[base]).to_numpy()
        lo, hi = np.quantile(y[ix].mean(1), [0.025, 0.975])
        out.append(
            [dist, name, base, x[name].mean(), x[base].mean(), y.mean(), lo, hi, (y < 0).sum()]
        )
a = pd.DataFrame(
    out, columns="distribution rule baseline mean baseline_mean diff low high wins".split()
)
a.to_csv(p / "pooled.csv", index=False)
print(a.query('distribution=="pos80"').round(6).to_string(index=False))
