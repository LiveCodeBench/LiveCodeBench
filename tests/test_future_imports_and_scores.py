import json
import types
import warnings

import pytest

from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness
from lcb_runner.evaluation.compute_scores import compute_scores
from lcb_runner.evaluation.testing_util import grade_call_based, grade_stdio


class TestFutureImportsInGrading:
    def test_grade_stdio_with_future_annotations(self):
        code = (
            "from __future__ import annotations\n\n"
            "def double(value: int | None) -> int:\n"
            "    return (value or 0) * 2\n\n"
            "def main() -> None:\n"
            "    n = int(input().strip())\n"
            "    print(double(n))\n\n"
            'if __name__ == "__main__":\n'
            "    main()\n"
        )
        results, metadata = grade_stdio(
            code,
            all_inputs=["21\n", "0\n"],
            all_outputs=["42\n", "0\n"],
            timeout=5,
        )
        assert results == [True, True], metadata
        assert "execution time" in metadata

    def test_grade_stdio_with_docstring_before_future_import(self):
        code = (
            '"""Solution using PEP 563 annotations."""\n'
            "from __future__ import annotations\n\n"
            "def solve(x: UndefinedForwardRef) -> int:\n"
            "    return int(x) + 1\n\n"
            "print(solve(input().strip()))\n"
        )
        results, metadata = grade_stdio(
            code,
            all_inputs=["9\n"],
            all_outputs=["10\n"],
            timeout=5,
        )
        assert results == [True], metadata

    def test_grade_call_based_with_future_annotations_class_solution(self):
        code = (
            "from __future__ import annotations\n\n"
            "class Solution:\n"
            "    def addPair(self, nums: list[int] | None) -> int:\n"
            "        return sum(nums or [])\n"
        )
        results, metadata = grade_call_based(
            code,
            all_inputs=["[2, 3]", "[10, -4]"],
            all_outputs=["5", "6"],
            fn_name="addPair",
            timeout=5,
        )
        assert results == [True, True], metadata
        assert "execution time" in metadata

    def test_grade_call_based_with_docstring_and_multiline_future_import(self):
        code = (
            '"""Call-based solution."""\n'
            "from __future__ import (\n"
            "    annotations,\n"
            ")\n\n"
            "def inc(x: NonExistentType) -> int:\n"
            "    return x + 1\n"
        )
        results, metadata = grade_call_based(
            code,
            all_inputs=["41"],
            all_outputs=["42"],
            fn_name="inc",
            timeout=5,
        )
        assert results == [True], metadata

    def test_invalid_late_future_import_still_raises_syntax_error(self):
        stdio_bad = (
            "x = 1\n"
            "from __future__ import annotations\n"
            "print(x)\n"
        )
        with pytest.raises(SyntaxError):
            grade_stdio(stdio_bad, all_inputs=["1\n"], all_outputs=["1\n"], timeout=5)

        call_bad = (
            "x = 1\n"
            "from __future__ import annotations\n"
            "def f(a):\n"
            "    return a + x\n"
        )
        with pytest.raises(SyntaxError):
            grade_call_based(
                call_bad, all_inputs=["1"], all_outputs=["2"], fn_name="f", timeout=5
            )

    def test_solutions_without_future_imports_remain_unchanged(self):
        stdio_res, stdio_meta = grade_stdio(
            "print(int(input()) + 1)",
            all_inputs=["41\n"],
            all_outputs=["42\n"],
            timeout=5,
        )
        assert stdio_res == [True], stdio_meta

        call_res, call_meta = grade_call_based(
            "class Solution:\n    def inc(self, x):\n        return x + 1\n",
            all_inputs=["41"],
            all_outputs=["42"],
            fn_name="inc",
            timeout=5,
        )
        assert call_res == [True], call_meta

    def test_check_correctness_end_to_end_with_future_annotations(self):
        stdio_sample = {
            "input_output": json.dumps({"inputs": ["7\n"], "outputs": ["14\n"]})
        }
        stdio_code = (
            "from __future__ import annotations\n\n"
            "def f(x: int | None) -> int:\n"
            "    return (x or 0) * 2\n\n"
            "print(f(int(input().strip())))\n"
        )
        res, meta = check_correctness(stdio_sample, stdio_code, timeout=5, debug=False)
        assert res == [True], meta

        call_sample = {
            "input_output": json.dumps(
                {"inputs": ["7"], "outputs": ["14"], "fn_name": "double"}
            )
        }
        call_code = (
            "from __future__ import annotations\n\n"
            "class Solution:\n"
            "    def double(self, x: int | None) -> int:\n"
            "        return (x or 0) * 2\n"
        )
        res, meta = check_correctness(call_sample, call_code, timeout=5, debug=False)
        assert res == [True], meta


class TestComputeScoresPassAtKGuard:
    def _make_args(self, eval_all_file, start_date=None, end_date=None, platform=None):
        return types.SimpleNamespace(
            eval_all_file=str(eval_all_file),
            start_date=start_date,
            end_date=end_date,
            platform=platform,
        )

    def test_skips_k_greater_than_num_samples_instead_of_reporting_one(
        self, tmp_path, capsys
    ):
        eval_records = [
            {
                "question_id": "q1",
                "contest_date": "2024-05-01T00:00:00",
                "platform": "leetcode",
                "difficulty": "easy",
                "graded_list": [False] * 10,
                "pass@1": 0.0,
            },
            {
                "question_id": "q2",
                "contest_date": "2024-05-02T00:00:00",
                "platform": "codeforces",
                "difficulty": "hard",
                "graded_list": [False] * 10,
                "pass@1": 0.0,
            },
        ]
        eval_file = tmp_path / "eval_all.json"
        eval_file.write_text(json.dumps(eval_records), encoding="utf-8")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compute_scores(self._make_args(eval_file))

        output = capsys.readouterr().out
        assert "Pass@1 =  0.0" in output
        assert "Pass@5 =  0.0" in output
        assert "Pass@10 =  0.0" in output
        for invalid_k in (25, 50, 100, 150, 200):
            assert f"Pass@{invalid_k}" not in output
        assert "Medium Pass@" not in output
        assert "nan" not in output.lower()
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    def test_empty_filtered_results_does_not_crash(self, tmp_path, capsys):
        eval_records = [
            {
                "question_id": "q1",
                "contest_date": "2024-05-01T00:00:00",
                "platform": "leetcode",
                "difficulty": "easy",
                "graded_list": [True, False],
                "pass@1": 0.5,
            }
        ]
        eval_file = tmp_path / "eval_all.json"
        eval_file.write_text(json.dumps(eval_records), encoding="utf-8")

        compute_scores(self._make_args(eval_file, platform="atcoder"))
        output = capsys.readouterr().out
        assert output.strip() == "0"

    def test_mixed_sample_counts_per_difficulty(self, tmp_path, capsys):
        eval_records = [
            {
                "question_id": "q1",
                "contest_date": "2024-05-01T00:00:00",
                "platform": "leetcode",
                "difficulty": "easy",
                "graded_list": [True] + [False] * 9,
                "pass@1": 0.1,
            },
            {
                "question_id": "q2",
                "contest_date": "2024-05-02T00:00:00",
                "platform": "codeforces",
                "difficulty": "hard",
                "graded_list": [False] * 5,
                "pass@1": 0.0,
            },
        ]
        eval_file = tmp_path / "eval_all.json"
        eval_file.write_text(json.dumps(eval_records), encoding="utf-8")

        compute_scores(self._make_args(eval_file))
        output = capsys.readouterr().out
        parsed = {}
        for line in output.splitlines():
            if " = " in line:
                key, val = line.split(" = ", 1)
                parsed[key.strip()] = float(val.strip())

        assert parsed["Pass@1"] == pytest.approx(0.05)
        assert parsed["Easy Pass@1"] == pytest.approx(0.1)
        assert parsed["Hard Pass@1"] == pytest.approx(0.0)
        assert parsed["Pass@5"] == pytest.approx(0.25)
        assert parsed["Easy Pass@5"] == pytest.approx(0.5)
        assert parsed["Hard Pass@5"] == pytest.approx(0.0)
        assert parsed["Easy Pass@10"] == pytest.approx(1.0)
        assert "Pass@10" not in parsed
        assert "Hard Pass@10" not in parsed
        assert "Pass@25" not in parsed
