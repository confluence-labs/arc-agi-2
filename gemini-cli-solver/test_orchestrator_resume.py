"""Regression tests: --resume must only skip task files that carry a final score."""
import argparse
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import orchestrator

SCORE = {"submitted": 1, "total": 1, "total_cost": 0.5}


def _args(resume: str) -> argparse.Namespace:
    return argparse.Namespace(
        tasks="all", num_agents=1, max_iterations=1, model="m", name=None,
        resume=resume, soft_training_feedback=False, concurrency=0,
    )


class ResumeTest(unittest.TestCase):
    def _run(self, files: dict[str, str]):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            results = run_dir / "task_results"
            results.mkdir(parents=True)
            for name, text in files.items():
                (results / f"{name}.json").write_text(text)
            ran: list[str] = []

            async def fake_process(task_id, args, rd, queue):
                ran.append(task_id)
                return {"task_id": task_id, "score": SCORE}

            with mock.patch.object(orchestrator, "RESULTS", Path(tmp) / "res"), \
                 mock.patch.object(orchestrator, "load_task_ids", return_value=sorted(files)), \
                 mock.patch.object(orchestrator, "process_task", fake_process):
                asyncio.run(orchestrator.run_all(_args(str(run_dir))))
            summary = json.loads((run_dir / "summary.json").read_text())
            return sorted(ran), summary

    def test_partial_file_is_rerun(self):
        ran, _ = self._run({"partial1": json.dumps({"agents": {"a": {"attempts": []}}})})
        self.assertEqual(ran, ["partial1"])

    def test_scored_file_is_skipped_and_kept_in_summary(self):
        ran, summary = self._run({"done1": json.dumps({"score": SCORE, "agents": {}})})
        self.assertEqual(ran, [])
        self.assertEqual(summary["tasks"]["done1"], SCORE)
        self.assertEqual(summary["total_tests"], 1)

    def test_corrupt_or_non_dict_json_is_rerun(self):
        ran, _ = self._run({"bad": "{not json", "lst": "[1, 2]", "num": "3"})
        self.assertEqual(ran, ["bad", "lst", "num"])


if __name__ == "__main__":
    unittest.main()
