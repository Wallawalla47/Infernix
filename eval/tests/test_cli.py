import io
import tempfile
import unittest
from contextlib import redirect_stderr
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest import mock

from infernix_eval.cli import (
    EXIT_CANCELLED,
    EXIT_CONFIG,
    EXIT_FAILED,
    EXIT_PREFLIGHT,
    main,
)


class CliTest(unittest.TestCase):
    def test_configuration_error_is_reported_to_stderr(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.yaml"
            path.write_text("schema_version: 2\n", encoding="utf-8")
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                status = main(["validate", "--config", str(path)])
            self.assertEqual(status, EXIT_CONFIG)
            self.assertIn("configuration error:", stderr.getvalue())

    def run_main(self, argv):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            status = main(argv)
        return status, stderr.getvalue()

    def test_summarize_of_a_missing_run_exits_with_the_missing_output_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, err = self.run_main(["summarize", "--run", str(Path(tmp) / "absent")])
        self.assertEqual(status, EXIT_FAILED)
        self.assertIn("not found:", err)

    def test_summarize_of_a_corrupt_summary_exits_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "summary.json").write_text("{not json", encoding="utf-8")
            status, _ = self.run_main(["summarize", "--run", tmp])
        self.assertEqual(status, EXIT_FAILED)

    def test_dependency_import_failures_exit_with_the_preflight_code(self):
        for exc in (ImportError("no module"), PackageNotFoundError("evalscope")):
            with self.subTest(exc=type(exc).__name__), mock.patch(
                "infernix_eval.cli.load_summary", side_effect=exc
            ):
                status, err = self.run_main(["summarize", "--run", "unused"])
            self.assertEqual(status, EXIT_PREFLIGHT)
            self.assertIn("dependency error:", err)

    def test_cancellation_exits_with_the_cancelled_code(self):
        with mock.patch("infernix_eval.cli.load_summary", side_effect=KeyboardInterrupt):
            status, err = self.run_main(["summarize", "--run", "unused"])
        self.assertEqual(status, EXIT_CANCELLED)
        self.assertIn("cancelled", err)


if __name__ == "__main__":
    unittest.main()
