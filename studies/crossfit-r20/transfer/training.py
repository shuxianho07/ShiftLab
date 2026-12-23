"""Selected definitions from the isolated ShiftLab baseline."""

from benchmark import MLP, TASKS, targets

import numpy as np, pandas as pd

import sys, hashlib, os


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
