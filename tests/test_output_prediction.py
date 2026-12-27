import unittest

from lcb_runner.evaluation.compute_test_output_prediction_metrics import (
    check_testcase_output,
    test_output_metrics as score_predictions,
)
from lcb_runner.lm_styles import LMStyle
from lcb_runner.utils.extraction_utils import extract_test_output_code


class TestOutputPrediction(unittest.TestCase):
    def test_multiline_prediction_counts_toward_pass_at_k(self):
        assertion = "assert solve([1, 2]) == [\n    [2, 1],\n    [1, 2],\n]"
        response = f"Example:\nassert solve([]) == []\n```python\n{assertion}\n```\nDone."
        predictions = [extract_test_output_code(response), "assert solve([1, 2]) == []"]
        metrics, results = score_predictions(
            [{"output": "[[2, 1], [1, 2]]"}], [predictions], k_list=[1, 2]
        )
        self.assertEqual(results, {0: [[True], [False]]})
        self.assertEqual(metrics["pass@1"], 0.5)
        self.assertEqual(metrics["pass@2"], 1.0)
        self.assertEqual(predictions[0], assertion)

    def test_multiline_input_inside_python_tags(self):
        assertion = "assert solve(\n    [1, 2],  # input\n) == -3"
        response = f"[PYTHON]\n{assertion}\n[/PYTHON]"
        prediction = extract_test_output_code(response, LMStyle.CodeLLaMaInstruct)
        self.assertEqual(prediction, assertion)
        self.assertTrue(check_testcase_output(prediction, "-3"))

    def test_rescore_multiline_assertion(self):
        prediction = "# expected output\nassert solve() == [\n    True, None,\n]"
        self.assertTrue(check_testcase_output(prediction, "[true, null]"))
        self.assertFalse(check_testcase_output(prediction, "[true, false]"))

    def test_single_line_and_plain_literals(self):
        response = "assert f() == 1\nassert f() == 2\nExplanation"
        self.assertEqual(extract_test_output_code(response), "assert f() == 2")
        self.assertTrue(check_testcase_output("assert f() == 2", "2"))
        self.assertTrue(check_testcase_output("['assert']", '["assert"]'))

    def test_incomplete_last_assertion_is_incorrect(self):
        response = "assert f() == [1]\nassert f() == [\n    1,"
        self.assertFalse(check_testcase_output(extract_test_output_code(response), "[1]"))

    def test_only_literal_outputs_are_scored(self):
        self.assertFalse(check_testcase_output("assert f() == sorted([2, 1])", "[1, 2]"))
