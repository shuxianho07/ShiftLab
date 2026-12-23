"""Selected definitions from the isolated ShiftLab baseline."""

from training import MLP, targets, datasets, digest, TASKS

import numpy as np, pandas as pd

tasks = list(TASKS)

other = [0, 1, 2, 4, 5]

models = ["shared", "split", "linear", "quad"]

choices = ["macro_val", "trend_val", "task_val"]

forms = ["plain", "square", "pairs", "threshold", "smooth"]


def problem(seed):
    x, val, tests = datasets(np.random.default_rng([20261218, 9357, seed]))
    rng = np.random.default_rng([20261218, 9358, seed])
    init = rng.integers(2**32, size=12)
    batch = int(init[-1])
    w = np.linspace(-1, 1, 16)
    v = np.linspace(-1, 1, 15)

    def components(z):
        return np.column_stack(
            [z @ w, (z * z) @ w, (z[:, 1:] * z[:, :-1]) @ v, np.sign(z) @ w, np.sin(3 * z) @ w]
        )

    u = components(x)
    m = u.mean(0)
    s = u.std(0)

    def lab(z, j):
        c = (components(z) - m) / s
        y = targets(z)
        y[:, 3] = c[:, 0] + (c[:, j] if j else 0)
        return y

    return x, val, tests, init, batch, lab
