import numpy as np
from training import MLP


class Direct(MLP):
    def __init__(self, seed, degree):
        self.degree = degree
        self.p = [np.random.default_rng(seed).normal(0, 0.25, (16 * degree, 1)), np.zeros(1)]

    def feat(self, x):
        return x if self.degree == 1 else np.column_stack([x, x * x])

    def predict(self, x):
        return self.feat(x) @ self.p[0] + self.p[1]

    def loss_grad(self, x, y):
        a = self.feat(x)
        e = a @ self.p[0] + self.p[1] - y
        g = 2 * e / e.size
        return np.mean(e**2), [a.T @ g, g.sum(0)]
