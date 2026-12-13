import json
import unittest

from lcb_runner.evaluation.pass_k_utils import compute_metrics_from_results
from lcb_runner.runner.runner_utils import merge_eval_results


class ResumeMetricsTests(unittest.TestCase):
    def test_repeated_resume_matches_a_single_run_after_json_round_trip(self):
        def batch(start, end):
            results = {i - start: [[i % 2 == 0], [True]] for i in range(start, end)}
            scores = compute_metrics_from_results(results, k_list=[1, 2])
            return [scores, results, [[f"task {i}"] for i in range(start, end)]]

        merged = batch(0, 2)
        for start, end in [(2, 5), (5, 14)]:
            previous = json.loads(json.dumps(merged))
            merged = merge_eval_results(previous, batch(start, end), start, end - start)
            self.assertEqual(
                json.loads(json.dumps(merged)), json.loads(json.dumps(batch(0, end)))
            )

    def test_scores_without_detail_keep_their_original_scale(self):
        old = [{"pass@1": 50.0}, {"0": [[True]], "1": [[False]]}]
        new = [{"pass@1": 100.0}, {0: [[True]], 1: [[True]]}]
        scores, verdicts = merge_eval_results(old, new, 2, 2)
        self.assertEqual(scores, {"pass@1": 75.0})
        self.assertEqual(verdicts, {0: [[True]], 1: [[False]], 2: [[True]], 3: [[True]]})

    def test_omit_k_not_supported_by_every_problem(self):
        old = {0: [[True]]}
        new = {0: [[False]] * 5}
        scores, _ = merge_eval_results(
            [compute_metrics_from_results(old), old],
            [compute_metrics_from_results(new), new],
            1,
            1,
        )
        self.assertEqual(scores, {"pass@1": 0.5, "detail": {"pass@1": {0: 1.0, 1: 0.0}}})
