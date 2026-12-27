import unittest

import numpy as np

from lcb_runner.evaluation.pass_k_utils import (
    compute_metrics_from_results,
    extract_instance_results,
)


class TestPassKUtils(unittest.TestCase):
    def test_no_verdicts_do_not_establish_a_pass(self):
        results = {0: [[]]}
        self.assertEqual(extract_instance_results(results), [[False]])
        metrics = compute_metrics_from_results(results, k_list=[1])
        self.assertEqual(metrics["pass@1"], 0.0)
        self.assertEqual(metrics["detail"]["pass@1"], {0: 0.0})

    def test_empty_generation_still_counts_as_an_attempt(self):
        results = {1: [[False], [-3]], 0: [np.array([]), [True, True]]}
        metrics = compute_metrics_from_results(results, k_list=[1, 2])
        self.assertEqual(metrics["detail"]["pass@1"], {0: 0.5, 1: 0.0})
        self.assertEqual(metrics["pass@1"], 0.25)
        self.assertEqual(metrics["pass@2"], 0.5)
        self.assertEqual(
            extract_instance_results(results), [[False, True], [False, False]]
        )
