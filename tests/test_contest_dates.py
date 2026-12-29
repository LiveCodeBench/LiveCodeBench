import json
from argparse import Namespace
from unittest.mock import patch

import pytest

from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
from lcb_runner.evaluation.compute_scores import compute_scores


@pytest.mark.parametrize("suffix", ["", "+05:30"])
def test_contest_day_matches_in_loader_and_scoring(tmp_path, capsys, suffix):
    dates = [
        "2024-02-28T23:59:59",
        "2024-02-29T00:00:00",
        "2024-02-29T15:00:00",
        "2024-02-29T23:59:59.999999",
        "2024-03-01T00:00:00",
    ]
    rows = [
        dict(
            question_title="title",
            question_content="question",
            platform="atcoder",
            question_id=str(i),
            contest_id="contest",
            contest_date=date + suffix,
            starter_code="",
            difficulty="easy",
            public_test_cases="[]",
            private_test_cases="[]",
            metadata="{}",
        )
        for i, date in enumerate(dates)
    ]
    day = "2024-02-29"
    with patch("lcb_runner.benchmarks.code_generation.load_dataset", return_value=rows):
        problems = load_code_generation_dataset(start_date=day, end_date=day)
    assert [p.question_id for p in problems] == ["1", "2", "3"]

    # Only the first problem of the three was solved, so a midnight-only
    # selection would incorrectly report 100% rather than one third.
    scores = [
        {
            "contest_date": row["contest_date"],
            "difficulty": difficulty,
            "graded_list": [i == 1] * 200,
            "pass@1": float(i == 1),
        }
        for i, row in enumerate(rows)
        for difficulty in ["easy", "medium", "hard"]
    ]
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(scores))
    args = Namespace(eval_all_file=path, start_date=day, end_date=day, platform=None)
    compute_scores(args)
    assert f"Pass@1: {1 / 3}" in capsys.readouterr().out
