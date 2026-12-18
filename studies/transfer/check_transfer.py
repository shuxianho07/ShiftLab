from pathlib import Path
from collections import defaultdict
from statistics import mean
import sys, csv, hashlib, math

base = Path(sys.argv[1] if len(sys.argv) > 1 else "results")


def get(name):
    with (base / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


a = get("audit")
assert len(a) == 200
for i in range(40):
    sub = [x for x in a if int(x["seed"]) == i and x["distribution"] != "high80"]
    for key in ["train", "validation", "sorted_columns"]:
        assert len(set(x[key] for x in sub)) == 1
assert len(set(x["train"] for x in a)) == 40 and len(set(x["test"] for x in a)) == 200
print("PASS exact column marginals, independent seeds and unique test matrices")
d = get("errors")
assert len(d) == 40 * 6 * 6 * 7
v = defaultdict(list)
for r in d:
    seed, dist, m, k, x = r.values()
    x = float(x)
    assert math.isfinite(x)
    for t in [k, "macro"] + ([] if k == "trend" else ["other_five"]):
        v[dist, t, m, seed].append(x)
p = get("contrasts")
assert len(p) == 336 and sum(x["primary"] == "True" for x in p) == 3
for z in p:
    a, b = z["left"], z["right"]
    delta = []
    for i in range(40):
        f = lambda m: mean(v[z["distribution"], z["task"], m, str(i)])
        delta.append(f(a) - f(b))
    assert abs(mean(delta) - float(z["diff"])) < 1e-12 and sum(t > 0 for t in delta) == int(
        z["positive"]
    )
    assert float(z["low"]) <= mean(delta) <= float(z["high"])
print("PASS independent aggregation of 336 paired comparisons")
a = get("audit")
u = get("linear_audit")
assert len(u) == 40 and not ({x["train"] for x in u} & {x["train"] for x in a})
raw = get("linear_errors")
assert len(raw) == 40 * 3 * 5 * 6
v = defaultdict(list)
for r in raw:
    seed, dist, m, k, x = r.values()
    x = float(x)
    assert math.isfinite(x)
    for t in [k, "macro"] + ([] if k == "trend" else ["other_five"]):
        v[dist, t, m, seed].append(x)
for z in get("linear_results"):

    def values(m):
        return [mean(v[z["distribution"], z["task"], m, str(i)]) for i in range(40, 80)]

    for m in ["linear", "full", "split"]:
        assert abs(mean(values(m)) - float(z[m])) < 1e-12
    assert sum(y < x for x, y in zip(values("full"), values("linear"))) == int(z["improved"])
print("PASS 40 independent follow-up seeds and all linear comparisons")
