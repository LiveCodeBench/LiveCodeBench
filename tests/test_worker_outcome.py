import json
import unittest
from unittest.mock import patch

from lcb_runner.evaluation import compute_code_generation_metrics as metrics


class TestWorkerOutcome(unittest.TestCase):
    def run_worker(self, alive, results, metadata):
        sample = {"input_output": json.dumps({"inputs": ["1", "2"]})}
        with (
            patch.object(metrics.multiprocessing, "Manager") as manager,
            patch.object(metrics.multiprocessing, "Process") as process,
        ):
            manager.return_value.list.side_effect = [results, metadata]
            worker = process.return_value
            worker.is_alive.return_value = alive
            worker.exitcode = 1
            outcome = metrics.check_correctness(sample, "", timeout=1, debug=False)
            if alive:
                worker.kill.assert_called_once()
                worker.join.assert_called_with()
            else:
                worker.kill.assert_not_called()
            return outcome

    def test_global_timeout(self):
        results, metadata = self.run_worker(True, [], [])
        self.assertEqual(results, [-1, -1])
        self.assertEqual(metadata["error_code"], -3)

    def test_incomplete_worker_exit(self):
        for partial in ([], [[True, True]]):
            with self.subTest(partial=partial):
                results, metadata = self.run_worker(False, partial, [])
                self.assertEqual(results, [-1, -1])
                self.assertEqual(metadata["error_code"], -5)

    def test_completed_worker(self):
        self.assertEqual(
            self.run_worker(False, [[True, True]], [{}]), ([True, True], {})
        )
