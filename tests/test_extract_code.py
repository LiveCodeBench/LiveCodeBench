import unittest

from lcb_runner.lm_styles import LMStyle
from lcb_runner.utils.extraction_utils import extract_code


class ExtractCodeTests(unittest.TestCase):
    def test_backticks_in_string(self):
        code = 'marker = "```"\nprint(marker)'
        response = f"```python\n{code}\n```"
        self.assertEqual(extract_code(response, LMStyle.CodeQwenInstruct), code)

    def test_backticks_in_comment(self):
        code = "print(1)  # show the ``` marker"
        self.assertEqual(extract_code(f"```\n{code}\n```", LMStyle.OpenAIChat), code)

    def test_inline_example_after_solution(self):
        response = "```python\nprint(1)\n```\n```python``` labels the block."
        self.assertEqual(extract_code(response, LMStyle.OpenAIChat), "print(1)")

    def test_last_block_with_indented_fences(self):
        response = "```python\nprint(0)\n```\n  ```\nprint(1)\n  ```"
        self.assertEqual(extract_code(response, LMStyle.OpenAIChat), "print(1)")

    def test_incomplete_block(self):
        self.assertEqual(extract_code("```python\nprint(1)", LMStyle.OpenAIChat), "")

    def test_generic_base_still_returns_raw_code(self):
        code = 'print("```")'
        self.assertEqual(extract_code(f"\n{code}\n", LMStyle.GenericBase), code)
