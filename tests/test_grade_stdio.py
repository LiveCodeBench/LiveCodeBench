import unittest
from unittest.mock import mock_open, patch

from lcb_runner.evaluation.testing_util import grade_stdio


class GradeStdioTest(unittest.TestCase):
    def test_open_zero_reads_each_test_case(self):
        # Keep any premature binding of open from reading the test runner's stdin.
        with patch("builtins.open", mock_open(read_data="0 0\n")):
            results, metadata = grade_stdio(
                "print(sum(map(int, open(0).read().split())))",
                ["2 3\n", "10 20\n"],
                ["5\n", "30\n"],
                timeout=5,
            )
        self.assertEqual(results, [True, True], metadata)
