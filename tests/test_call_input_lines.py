import json
import unittest
from unittest.mock import patch

from lcb_runner.evaluation import testing_util


class CallInputTests(unittest.TestCase):
    def grade(self, inputs, outputs):
        class Solution:
            def pair(self, first, second):
                return [first, second]

        with patch.object(testing_util, "compile_code", return_value=Solution()):
            return testing_util.grade_call_based("", inputs, outputs, "pair", timeout=5)

    def test_final_line_terminator_is_not_an_extra_argument(self):
        inputs = ["1\n2\n", "3\r\n4\r\n", "5\n6"]
        results, metadata = self.grade(inputs, ["[1, 2]", "[3, 4]", "[5, 6]"])
        self.assertEqual(results, [True, True, True], metadata)

    def test_preserves_string_contents(self):
        results, metadata = self.grade(['""\n"a\u2028b"\n'], ['["", "a\u2028b"]'])
        self.assertEqual(results, [True], metadata)

    def test_invalid_argument_is_still_rejected(self):
        with self.assertRaises(json.JSONDecodeError):
            self.grade(["1\n\n2\n"], ["[1, 2]"])
