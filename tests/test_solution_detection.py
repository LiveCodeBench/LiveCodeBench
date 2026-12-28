import unittest

from lcb_runner.evaluation.testing_util import grade_call_based, grade_stdio


class SolutionDetectionTests(unittest.TestCase):
    def test_stdio_can_define_a_local_solution_class(self):
        code = """class Solution:
    def double(self, n):
        return 2 * n

print(Solution().double(int(input())))
"""
        grades, metadata = grade_stdio(code, ["3", "5"], ["6", "10"], timeout=5)
        self.assertEqual(grades, [True, True], metadata)

    def test_comment_does_not_hide_a_module_function(self):
        code = "# No class Solution needed here\ndef double(n): return 2 * n"
        grades, metadata = grade_call_based(code, ["3"], ["6"], "double", timeout=5)
        self.assertEqual(grades, [True], metadata)

    def test_solution_class_with_extra_whitespace(self):
        code = "class  Solution:\n    def double(self, n): return 2 * n"
        grades, metadata = grade_call_based(code, ["3"], ["6"], "double", timeout=5)
        self.assertEqual(grades, [True], metadata)

    def test_regular_solution_class(self):
        code = "class Solution:\n    def double(self, n): return 2 * n"
        grades, metadata = grade_call_based(code, ["3"], ["6"], "double", timeout=5)
        self.assertEqual(grades, [True], metadata)
