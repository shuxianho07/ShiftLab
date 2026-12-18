"""Rebuild model choices and count dense matrix products independently."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

out = Path(sys.argv[1])
b = out / "budget"
errors = pd.read_csv(b / "budget_errors.csv")
v = pd.read_csv(b / "budget_validation.csv")
assert set(errors.seed) == set(range(128, 152))
assert not errors.duplicated(["seed", "form", "distribution", "finalists"]).any()
assert not v.duplicated(["seed", "form", "model"]).any()
assert np.isfinite(errors.select_dtypes("number")).all().all()


def cost(h, k):
    # input->hidden forward + weight gradient, output also backpropagates to hidden
    return h * (2 * 16 + 3 * k)


mac = {
    "shared": (1200, cost(64, 6)),
    "split": (1244, cost(53, 5) + cost(17, 1)),
    "linear": (1225, cost(66, 5) + 2 * 16),
    "quad": (1231, cost(65, 5) + 2 * 32),
}
full = sum(steps * m for steps, m in mac.values()) * 128
for (seed, form), a in v.groupby(["seed", "form"]):
    assert len(a) == 4 and set(a.model) == set(mac)
    group = errors[(errors.seed == seed) & (errors.form == form)]
    control = group[group.finalists == 4].set_index("distribution").macro
    for n in (1, 2, 4):
        live = a.nsmallest(n, "early")
        choice = live.nsmallest(1, "final").model.iloc[0]
        count = (
            sum(
                (steps if k in set(live.model) else steps // 4) * m for k, (steps, m) in mac.items()
            )
            * 128
        )
        h = group[group.finalists == n].set_index("distribution")
        assert len(h) == 5 and h.chosen.eq(choice).all() and h.train_mac.eq(count).all()
        np.testing.assert_allclose(h.fraction, count / full, atol=1e-12, rtol=0)
        np.testing.assert_allclose(h.macro - control, h.delta, atol=1e-12, rtol=0)
print("PASS early rankings, final choices, paired deltas and cost of all 360 selection runs")
sources = {
    "transfer/linear_results.csv": "task in ['trend','macro','other_five']",
    "nonlinear/summary.csv": "task=='macro' and distribution=='pos80'",
    "selection/pooled.csv": None,
    "budget/budget_summary.csv": None,
    "budget/budget_by_family.csv": None,
}
for name, condition in sources.items():
    table = pd.read_csv(out / name)
    if condition:
        table = table.query(condition).reset_index(drop=True)
    target = Path(__file__).parent / "results" / name.replace("/", "_")
    if sys.argv[2:] == ["--write-snapshots"]:
        target.parent.mkdir(exist_ok=True)
        table.to_csv(target, index=False, float_format="%.10g")
    pd.testing.assert_frame_equal(
        table, pd.read_csv(target), check_dtype=False, rtol=1e-7, atol=1e-8
    )
print("PASS five checked-in summary tables")
