import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from unittest.mock import call, patch

import pytest

from lcb_runner.benchmarks.code_execution import CodeExecutionProblem
from lcb_runner.evaluation import compute_code_execution_metrics as execution_metrics
from lcb_runner.evaluation.pass_k_utils import estimate_pass_at_k
from lcb_runner.utils.extraction_utils import extract_execution_code


CODE = "def add(a, b):\n    return a + b"
INPUT = "add(1, 2)"
OUTPUT = "3"


@pytest.mark.parametrize(
    "generations,checked_results,expected",
    [
        (
            [INPUT, "3", INPUT, "0", INPUT],
            [True, False],
            [False, True, False, False, False],
        ),
        (["3", INPUT, INPUT, INPUT, INPUT], [True], [True, False, False, False, False]),
        (["0", INPUT], [False], [False, False]),
    ],
)
def test_evaluate_score_keeps_one_verdict_per_generation(
    generations, checked_results, expected
):
    with patch.object(
        execution_metrics, "check_correctness", side_effect=checked_results
    ) as checker:
        results = execution_metrics.evaluate_score((generations, (CODE, INPUT, OUTPUT)))

    assert results == expected
    assert checker.call_args_list == [
        call(
            f"{execution_metrics.BASE_IMPORTS}\n{CODE}\nassert {OUTPUT} == {generation}",
            3,
        )
        for generation in generations
        if INPUT not in generation
    ]


def test_echo_verdicts_survive_extraction_metrics_and_saved_evaluation():
    problem = CodeExecutionProblem(
        question_id="synthetic",
        contest_id="synthetic",
        contest_date=datetime(2024, 1, 1),
        difficulty="easy",
        function_name="add",
        code=CODE,
        input=INPUT,
        output=OUTPUT,
        id="0",
        problem_id="synthetic",
        numsteps=1,
    )
    output_list = [
        f"assert {INPUT} == {OUTPUT}",
        *[f"assert {INPUT} == {INPUT}"] * 4,
    ]
    predictions = [extract_execution_code(output, None) for output in output_list]
    with (
        patch.object(execution_metrics, "check_correctness", return_value=True) as checker,
        patch.object(
            execution_metrics,
            "ProcessPoolExecutor",
            side_effect=lambda: ThreadPoolExecutor(max_workers=1),
        ),
    ):
        metrics, results = execution_metrics.code_execution_metrics(
            [problem.get_evaluation_sample()], [predictions]
        )

    graded_list = [result[0] for result in results[0]]
    saved = json.loads(
        json.dumps(
            problem.insert_output_evaluation(output_list, predictions, graded_list)
        )
    )

    assert checker.call_count == 1
    assert metrics["pass@1"] == pytest.approx(20.0)
    assert saved["pass@1"] == pytest.approx(0.2)
    assert list(zip(saved["pred_list"], saved["graded_list"])) == [
        ("3", True),
        *[(INPUT, False)] * 4,
    ]
    score = estimate_pass_at_k(
        [len(saved["graded_list"])], [sum(saved["graded_list"])], 1
    )
    assert score[0] == pytest.approx(0.2)
