import csv, math, hashlib
from collections import defaultdict
from statistics import mean
from pathlib import Path
import sys

base = Path(sys.argv[1] if len(sys.argv) > 1 else "results")


def read(n):
    with (base / (n + ".csv")).open() as f:
        return list(csv.DictReader(f))


a = read("audit")
assert len(a) == 24 * 5
for i in range(80, 104):
    sub = [r for r in a if int(r["seed"]) == i]
    assert len(sub) == 5
    assert (
        len({r["train"] for r in sub}) == 1
        and len({r["sorted_columns"] for r in sub if r["distribution"] != "high80"}) == 1
    )
assert len({r["train"] for r in a}) == 24 and len({r["test"] for r in a}) == 120
raw = read("errors")
assert len(raw) == 24 * 5 * 5 * 4 * 6
v = defaultdict(list)
for r in raw:
    assert math.isfinite(float(r["nrmse"]))
    for task in [r["task"], "macro"] + ([] if r["task"] == "trend" else ["other_five"]):
        v[r["alpha"], r["distribution"], r["model"], task, r["seed"]].append(float(r["nrmse"]))
s = read("summary")
assert len(s) == 5 * 5 * 3 * 8
for r in s:

    def vals(model):
        return [
            mean(v[r["alpha"], r["distribution"], model, r["task"], str(i)]) for i in range(80, 104)
        ]

    x, y = vals("full"), vals(r["model"])
    d = [b - a for a, b in zip(x, y)]
    assert abs(mean(x) - float(r["full"])) < 1e-12 and abs(mean(y) - float(r["nrmse"])) < 1e-12
    assert abs(mean(d) - float(r["change"])) < 1e-12 and sum(z < 0 for z in d) == int(r["improved"])
    assert float(r["low"]) <= mean(d) <= float(r["high"])
o = read("oracle")
assert len(o) == 24 * 5 * 5 * 2
assert max(float(r["nrmse"]) for r in o if r["model"] == "quadratic") < 1e-10
assert (
    max(float(r["nrmse"]) for r in o if r["model"] == "linear" and float(r["alpha"]) == 0) < 1e-10
)
print(
    "PASS 24 new paired seeds, 120 test matrices, exact empirical column marginals, 14,400 error rows, 600 independently re-aggregated comparisons, correct OLS specification"
)
# Budget MAC: 2*d*h + 3*h*k for MLP, 2*d*k direct; does not include optimizer/activation/feature ops.
for name, p, steps, mac in [
    ("full", 1478, 1200, 3200),
    ("split", 1478, 1244, 3086),
    ("linear", 1474, 1225, 3134),
    ("quadratic", 1468, 1231, 3119),
]:
    gap = steps * mac / (1200 * 3200) - 1
    assert abs(gap) < 0.001
    print(name, p, steps, mac, steps * mac * 128, round(gap * 100, 5))
