"""Confirm the task-sharing finding on fresh draws; see COMPUTE_MATCHED_PLAN.md."""
import argparse
import csv
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from benchmark import MLP, TASKS, sample, targets
from investigate import count_params, matched_width

WIDTH, HIDDEN, BATCH, STEPS = 16, 64, 128, 1200
VALIDATION, TEST, CHECKS = 1024, 2048, 24
NAMESPACE = (20261130, 513819)
SIZES, SEEDS = (256, 1024, 4096), tuple(range(10))
SPLITS = ('iid', 'scale', 'heavy_tail', 'correlated')
REFERENCES = ('matched_compute', 'wide_compute', 'matched_equal_steps', 'ridge')


def train_macs_per_step(h, outputs):
    return BATCH * h * (2 * WIDTH + 3 * outputs)


def validation_macs(h, outputs):
    return CHECKS * VALIDATION * h * (WIDTH + outputs)


def matched_steps(anchor_macs, hidden, count):
    available = anchor_macs - count * validation_macs(hidden, 1)
    steps = round(available / (count * train_macs_per_step(hidden, 1)))
    if steps < CHECKS:
        raise ValueError('Budget cannot support the fixed validation schedule.')
    return steps


def checkpoint_schedule(n):
    return tuple((k * n + CHECKS // 2) // CHECKS for k in range(1, CHECKS + 1))


def dataset(seed, sizes, validation, test):
    streams = np.random.SeedSequence([*NAMESPACE, seed]).spawn(6)
    return (
        sample(np.random.default_rng(streams[0]), max(sizes), WIDTH, 'iid'),
        sample(np.random.default_rng(streams[1]), validation, WIDTH, 'iid'),
        {name: sample(np.random.default_rng(stream), test, WIDTH, name)
         for name, stream in zip(SPLITS, streams[2:])},
    )


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def gain_stats(d):
    d = np.asarray(d)
    draws = np.random.default_rng(20261130513819).integers(len(d), size=(20000, len(d)))
    lo, hi = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
    return dict(gain=float(d.mean()), ci_low=float(lo), ci_high=float(hi),
                positive_seeds=int((d > 0).sum()), seeds=len(d))


def run(out, smoke=False):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Output directory must be empty; old results will not be overwritten.')
    sizes, seeds = ((256,), (99,)) if smoke else (SIZES, SEEDS)
    validation, test = (32, 32) if smoke else (VALIDATION, TEST)
    m = len(TASKS)
    mh = matched_width(WIDTH, HIDDEN, m)
    anchor = STEPS * train_macs_per_step(HIDDEN, m) + validation_macs(HIDDEN, m)
    specs = {
        'matched_compute': (mh, matched_steps(anchor, mh, m)),
        'wide_compute': (HIDDEN, matched_steps(anchor, HIDDEN, m)),
        'matched_equal_steps': (mh, STEPS),
    }
    (out / 'config.json').write_text(json.dumps(dict(
        sizes=sizes, seeds=seeds, validation=validation, test=test, width=WIDTH,
        hidden=HIDDEN, batch=BATCH, checks=CHECKS, shared_steps=STEPS, namespace=NAMESPACE,
        specialist_width_and_steps=specs, source_protocol_commit='445a9ad', smoke=smoke), indent=2) + '\n')
    (out / 'environment.json').write_text(json.dumps(dict(
        python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
        openblas_num_threads=os.getenv('OPENBLAS_NUM_THREADS')), indent=2) + '\n')
    rows, budgets, hashes, scores = [], [], [], {}
    for seed in seeds:
        pool, vx, tests = dataset(seed, sizes, validation, test)
        py, vy = targets(pool), targets(vx)
        reference = np.maximum(py.std(0), 1e-8)
        for name, x in {'training_pool': pool, 'validation': vx, **tests}.items():
            hashes.append(dict(seed=seed, split=name, shape=list(x.shape),
                               sha256=hashlib.sha256(x.astype('<f8', copy=False).tobytes()).hexdigest()))
        for n in sizes:
            x = pool[:n]
            mu, sd = py[:n].mean(0), np.maximum(py[:n].std(0), 1e-8)
            y, yv = (py[:n] - mu) / sd, (vy - mu) / sd

            def fit(hidden, steps, task=None):
                ids = slice(None) if task is None else slice(task, task + 1)
                outputs = m if task is None else 1
                init = seed if task is None else seed * 100 + task
                return MLP(WIDTH, hidden, outputs, init).fit(
                    x, y[:, ids], steps, BATCH, seed, (vx, yv[:, ids]),
                    validation_steps=checkpoint_schedule(steps))

            families = {}
            for method, (hidden, steps) in {'shared': (HIDDEN, STEPS), **specs}.items():
                start = time.perf_counter()
                if method == 'shared':
                    models = [fit(hidden, steps)]
                    outputs = m
                else:
                    models = [fit(hidden, steps, task) for task in range(m)]
                    outputs = 1
                families[method] = models
                budgets.append(dict(
                    seed=seed, train=n, method=method, model_count=len(models), hidden=hidden,
                    parameters=len(models) * count_params(WIDTH, hidden, outputs),
                    steps_per_model=steps,
                    train_macs=len(models) * steps * train_macs_per_step(hidden, outputs),
                    validation_macs=len(models) * CHECKS * validation * hidden * (WIDTH + outputs),
                    validation_steps=checkpoint_schedule(steps),
                    selected_steps=[model.best_step for model in models],
                    wall_seconds=time.perf_counter() - start,
                ))

            design = np.column_stack([x, np.ones(n)])
            penalty = np.eye(WIDTH + 1) * .001
            penalty[-1, -1] = 0
            ridge = np.linalg.solve(design.T @ design + penalty, design.T @ y)
            for split, xx in tests.items():
                truth = targets(xx)
                preds = {method: np.column_stack([model.predict(xx) for model in models])
                         for method, models in families.items()}
                preds['ridge'] = np.column_stack([xx, np.ones(len(xx))]) @ ridge
                for method, standardized in preds.items():
                    error = standardized * sd + mu - truth
                    rmse = np.sqrt(np.mean(error**2, axis=0))
                    mae = np.mean(np.abs(error), axis=0)
                    nrmse = rmse / reference
                    if not np.all(np.isfinite(nrmse)):
                        raise ArithmeticError(f'Non-finite result: {seed}, {n}, {method}, {split}')
                    scores[seed, n, split, method] = float(nrmse.mean())
                    for j, task in enumerate(TASKS):
                        rows.append(dict(seed=seed, train=n, split=split, method=method, task=task,
                                         rmse=rmse[j], nrmse=nrmse[j], mae=mae[j]))
            print(f'Completed seed={seed}, train={n}', flush=True)

    summaries, paired = [], []
    for n in sizes:
        for split in SPLITS:
            shared = np.array([scores[s, n, split, 'shared'] for s in seeds])
            for method in REFERENCES:
                base = np.array([scores[s, n, split, method] for s in seeds])
                for s, x, y in zip(seeds, shared, base):
                    paired.append(dict(seed=s, train=n, split=split, reference=method,
                                       shared_nrmse=x, baseline_nrmse=y, gain=y-x))
                summaries.append(dict(train=n, split=split, reference=method, shared_nrmse=shared.mean(),
                                      baseline_nrmse=base.mean(), **gain_stats(base - shared)))
    write_csv(out / 'metrics.csv', rows)
    write_csv(out / 'summary.csv', summaries)
    write_csv(out / 'paired.csv', paired)
    (out / 'budgets.json').write_text(json.dumps(budgets, indent=2) + '\n')
    (out / 'split_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n')
    if not smoke:
        def gain(s, n):
            return scores[s, n, 'iid', 'matched_compute'] - scores[s, n, 'iid', 'shared']
        (out / 'crossover.json').write_text(json.dumps(gain_stats(
            [gain(s, 4096) - gain(s, 256) for s in seeds]), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('compute_confirmation'))
    parser.add_argument('--smoke', action='store_true', help='Use separate seed 99 and tiny evaluation sets.')
    args = parser.parse_args()
    run(args.output, args.smoke)
