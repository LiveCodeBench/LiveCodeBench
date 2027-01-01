from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from lcb_runner.runner.base_runner import BaseRunner
from lcb_runner.utils.multiprocess import TaskResult, TaskRunStatus


class ParallelBatchTests(TestCase):
    def make_runner(self, n):
        args = SimpleNamespace(use_cache=False, n=n, multiprocess=2)
        return BaseRunner(args, None)

    def test_failed_request_does_not_shift_later_cached_outputs(self):
        runner = self.make_runner(2)
        runner.args.use_cache = True
        runner.cache = {}
        results = [
            TaskResult(TaskRunStatus.SUCCESS, ["a", "b"]),
            TaskResult(TaskRunStatus.EXCEPTION),
            TaskResult(TaskRunStatus.SUCCESS, ["c", "d"]),
        ]
        with patch(
            "lcb_runner.runner.base_runner.run_tasks_in_parallel", return_value=results
        ):
            outputs = runner.run_batch(["first", "retry", "last"])

        self.assertEqual(outputs, [["a", "b"], ["", ""], ["c", "d"]])
        self.assertEqual(runner.cache, {"first": ["a", "b"], "last": ["c", "d"]})

    def test_single_sample_timeout_still_returns_a_list(self):
        runner = self.make_runner(1)
        with patch(
            "lcb_runner.runner.base_runner.run_tasks_in_parallel",
            return_value=[TaskResult(TaskRunStatus.TIMEOUT)],
        ):
            self.assertEqual(runner.run_batch(["prompt"]), [[""]])
