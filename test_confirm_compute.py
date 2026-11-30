import unittest

import numpy as np

import confirm_compute as c
from investigate import dataset as exploratory_dataset, matched_width


class ConfirmationDesign(unittest.TestCase):
    def test_budget_and_checkpoints(self):
        m = 6
        anchor = c.STEPS * c.train_macs_per_step(c.HIDDEN, m) + c.validation_macs(c.HIDDEN, m)
        for h in (matched_width(c.WIDTH, c.HIDDEN, m), c.HIDDEN):
            steps = c.matched_steps(anchor, h, m)
            cost = m * (steps * c.train_macs_per_step(h, 1) + c.validation_macs(h, 1))
            self.assertLessEqual(abs(cost - anchor), m * c.train_macs_per_step(h, 1) / 2)
            checkpoints = c.checkpoint_schedule(steps)
            self.assertEqual(len(set(checkpoints)), c.CHECKS)
            self.assertEqual(checkpoints[-1], steps)

    def test_new_reproducible_split_namespace(self):
        train, val, tests = c.dataset(0, (256,), 32, 32)
        old_train, old_val, old_tests = exploratory_dataset(0, 256, 32, 32, c.WIDTH)
        train2, val2, tests2 = c.dataset(0, (256,), 32, 32)
        for x, old, x2 in [(train, old_train, train2), (val, old_val, val2),
                           *[(tests[k], old_tests[k], tests2[k]) for k in c.SPLITS]]:
            self.assertFalse(np.array_equal(x, old))
            np.testing.assert_array_equal(x, x2)
        self.assertFalse(np.array_equal(val, tests['iid']))

    def test_paired_summary_sign(self):
        s = c.gain_stats([0.01] * 10)
        self.assertAlmostEqual(s['gain'], 0.01)
        self.assertGreater(s['ci_low'], 0)
        self.assertEqual(s['positive_seeds'], 10)
