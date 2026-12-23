"""Selected definitions from the isolated ShiftLab baseline."""

import numpy as np

TASKS = ("mean", "volatility", "max_drawdown", "trend", "positive_fraction", "tail_loss")


def targets(x):
    """Functions over bounded synthetic return windows; no market prediction."""
    wealth = np.cumprod(1 + x * 0.05, axis=1)
    # Include initial capital in the high-water mark.
    peak = np.maximum.accumulate(np.column_stack([np.ones(len(x)), wealth]), axis=1)[:, 1:]
    time = np.linspace(-1, 1, x.shape[1])
    return np.column_stack(
        [
            x.mean(1),
            x.std(1),
            (1 - wealth / peak).max(1),
            x @ time / (time @ time),
            (x > 0).mean(1),
            -np.sort(x, axis=1)[:, : max(1, x.shape[1] // 5)].mean(1),
        ]
    )


class MLP:
    """Two-layer neural network with explicit gradients and Adam optimization."""

    def __init__(self, inputs, hidden, outputs, seed):
        rng = np.random.default_rng(seed)
        self.p = [
            rng.normal(0, np.sqrt(2 / inputs), (inputs, hidden)),
            np.zeros(hidden),
            rng.normal(0, np.sqrt(1 / hidden), (hidden, outputs)),
            np.zeros(outputs),
        ]

    def predict(self, x):
        a, b, c, d = self.p
        return np.tanh(x @ a + b) @ c + d

    def loss_grad(self, x, y):
        a, b, c, d = self.p
        h = np.tanh(x @ a + b)
        error = h @ c + d - y
        g = 2 * error / error.size
        dh = (g @ c.T) * (1 - h * h)
        return np.mean(error**2), [x.T @ dh, dh.sum(0), h.T @ g, g.sum(0)]

    def fit(self, x, y, steps, batch, seed, validation=None):
        rng = np.random.default_rng(seed)
        m, v = [np.zeros_like(p) for p in self.p], [np.zeros_like(p) for p in self.p]
        best_loss = float("inf")
        best_weights = None
        self.history = []
        self.best_step = steps
        for step in range(1, steps + 1):
            idx = rng.integers(len(x), size=min(batch, len(x)))
            _, grads = self.loss_grad(x[idx], y[idx])
            for j, g in enumerate(grads):
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                self.p[j] -= (
                    0.003 * (m[j] / (1 - 0.9**step)) / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
                )
            if validation is not None and (step % 50 == 0 or step == steps):
                vx, vy = validation
                loss = float(np.mean((self.predict(vx) - vy) ** 2))
                self.history.append(dict(step=step, validation_mse=loss))
                if loss < best_loss:
                    best_loss = loss
                    best_weights = [p.copy() for p in self.p]
                    self.best_step = step
        if best_weights is not None:
            self.p = best_weights
        return self
