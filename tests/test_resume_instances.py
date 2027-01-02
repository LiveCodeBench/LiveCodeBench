import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lcb_runner.runner import main as runner
from lcb_runner.utils.scenarios import Scenario


class ResumeTest(unittest.TestCase):
    def check_resume(self, scenario, first, second):
        args = SimpleNamespace(
            model="model",
            scenario=scenario,
            debug=False,
            continue_existing=False,
            continue_existing_with_eval=True,
            evaluate=True,
            cot_code_execution=False,
        )
        saved = dict(first, output_list=["previous"], pred_list=["old"])
        pending = SimpleNamespace(**second)
        pending.insert_output = Mock(
            return_value=dict(second, output_list=["new"], pred_list=["pred"])
        )
        pending.insert_output_evaluation = Mock(return_value=second)
        benchmark = [SimpleNamespace(**first), pending]
        model = SimpleNamespace(model_repr="model")
        backend = Mock()
        backend.run_main.return_value = [["new"]]
        metrics = Mock(return_value=[{}, {}])

        with TemporaryDirectory() as folder:
            path = Path(folder) / "results.json"
            path.with_name("results_eval_all.json").write_text(json.dumps([saved]))
            with patch.multiple(
                runner,
                get_args=lambda: args,
                LanguageModelStore={"model": model},
                build_prompt_benchmark=lambda args: (benchmark, None),
                get_output_path=lambda *args: str(path),
                build_runner=lambda *args: backend,
                combine_results=lambda *args: [(["new"], ["pred"])],
                get_metrics=metrics,
                extract_instance_results=lambda results: [[True]],
            ):
                runner.main()

            backend.run_main.assert_called_once_with([pending], None)
            metrics.assert_called_once_with(
                scenario, args, [pending], [(["new"], ["pred"])]
            )
            self.assertEqual(len(json.loads(path.read_text())), 2)

    def test_other_test_of_same_question(self):
        self.check_resume(
            Scenario.testoutputprediction,
            {"question_id": "q", "test_id": 1},
            {"question_id": "q", "test_id": 2},
        )

    def test_other_execution_of_same_question(self):
        self.check_resume(
            Scenario.codeexecution,
            {"question_id": "q", "id": "q_1"},
            {"question_id": "q", "id": "q_2"},
        )
