import json
import tempfile
import unittest
from pathlib import Path

from infernix_eval.result import DatasetResult, ResultCounts, write_summary


class ReportTest(unittest.TestCase):
    def test_writes_stable_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = DatasetResult(
                job_id="aime25",
                backend="mock",
                dataset="aime25",
                status="completed",
                primary_metric="accuracy",
                metrics={"accuracy": 0.5},
                counts=ResultCounts(planned=30, completed=30, scored=30),
                duration_seconds=12.5,
            )
            write_summary(root, "run", "completed", [result])
            payload = json.loads((root / "summary.json").read_text())
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["results"][0]["counts"]["planned"], 30)
            self.assertIn(
                "| aime25 | mock | aime25 |", (root / "summary.md").read_text()
            )

    def test_labels_cannot_break_the_table(self):
        # DR-076: a pipe or a line break in a label stays inside its cell; the score and status columns hold
        # the report's values.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = DatasetResult(
                job_id="a|b",
                backend="mock",
                dataset="gpqa|diamond\nsecond line",
                status="completed",
                primary_metric="acc|norm",
                metrics={"acc|norm": 0.25},
                counts=ResultCounts(planned=4, completed=4, scored=4),
                duration_seconds=1.0,
            )
            write_summary(root, "run", "completed", [result])
            row = [
                line for line in (root / "summary.md").read_text().splitlines() if "mock" in line
            ][0]
            cells = [c.strip() for c in row.replace("\\|", "\0").strip("|").split("|")]
            self.assertEqual(len(cells), 9)
            self.assertEqual(cells[2].replace("\0", "|"), "gpqa|diamond second line")
            self.assertEqual((cells[5], cells[3]), ("0.250000", "completed"))


if __name__ == "__main__":
    unittest.main()
