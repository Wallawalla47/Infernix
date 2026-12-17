import os
import tempfile
import unittest
from pathlib import Path

from infernix_eval.config import ConfigError, load_config
from infernix_eval.secrets import resolve_target

BASE = """
schema_version: 1
targets:
  api:
    protocol: openai_chat
    base_url: http://127.0.0.1:8000/v1
    model: test-model
    max_concurrency: 2
suites:
  test:
    jobs:
      - id: one
        backend: mock
        dataset: mock
        target: api
runtime:
  runs_dir: {runs_dir}
"""


class ConfigTest(unittest.TestCase):
    def write(self, text: str, root: Path) -> Path:
        path = root / "config.yaml"
        path.write_text(text, encoding="utf-8")
        return path

    def test_loads_strict_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = BASE.replace(
                "target: api",
                "target: api\n        generation:\n          parallel_tool_calls: true",
            )
            config = load_config(self.write(text.format(runs_dir=root / "runs"), root))
            self.assertEqual(config.target("api").max_concurrency, 2)
            self.assertEqual(config.suite("test").jobs[0].backend, "mock")
            self.assertTrue(
                config.suite("test").jobs[0].generation["parallel_tool_calls"]
            )

    def test_rejects_literal_api_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = BASE.replace(
                "max_concurrency: 2", "max_concurrency: 2\n    api_key: secret"
            )
            with self.assertRaisesRegex(ConfigError, "unknown field.*api_key"):
                load_config(self.write(text.format(runs_dir=root / "runs"), root))

    def test_nonfinite_limit_is_a_configuration_error(self):
        for literal in (".nan", "-.nan", ".inf", "-.inf"):
            with self.subTest(limit=literal), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                text = BASE.replace(
                    "target: api", f"target: api\n        limit: {literal}"
                )
                with self.assertRaisesRegex(ConfigError, r"jobs\[0\]\.limit"):
                    load_config(self.write(text.format(runs_dir=root / "runs"), root))

    def test_ambiguous_documents_and_nonfinite_policy_are_refused(self):
        # DR-534: ids that differ only in case share a directory on a case-folding volume
        # DR-535: a repeated mapping key silently drops the first block
        # DR-536: nonfinite durations
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def load(text):
                return load_config(self.write(text.format(runs_dir=root / "runs"), root))

            two_jobs = BASE.replace(
                "        target: api\n",
                "        target: api\n      - id: ONE\n        backend: mock\n        dataset: mock\n"
                "        target: api\n",
            )
            with self.assertRaisesRegex(ConfigError, "duplicate job ids"):
                load(two_jobs)
            twice = BASE.replace("runtime:", "  test:\n    jobs:\n      - id: other\n"
                                 "        backend: mock\n        dataset: x\nruntime:")
            with self.assertRaisesRegex(ConfigError, "duplicate key 'test'"):
                load(twice)
            for field in ("timeout_seconds", "retry_interval_seconds"):
                for literal in (".nan", ".inf"):
                    text = BASE.replace(
                        "max_concurrency: 2",
                        f"max_concurrency: 2\n    request:\n      {field}: {literal}",
                    )
                    with self.assertRaisesRegex(ConfigError, "finite"):
                        load(text)
            with self.assertRaisesRegex(ConfigError, "finite"):
                load(BASE + "  progress:\n    heartbeat_seconds: .nan\n")

    def test_relative_dataset_paths_are_made_absolute_beside_the_configuration(self):
        # DR-549: the dataset a resume reads cannot depend on the directory it is started from
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = BASE.replace("backend: mock", "backend: evalscope").replace(
                "target: api",
                "target: api\n        backend_args:\n          dataset_dir: data/corpus\n"
                "          dataset_args:\n            local_path: ../shared/needle",
            )
            config = load_config(self.write(text.format(runs_dir=root / "runs"), root))
            args = config.suite("test").jobs[0].backend_args
            self.assertEqual(args["dataset_dir"], str((root / "data" / "corpus").resolve()))
            self.assertEqual(args["dataset_args"]["local_path"], str((root.parent / "shared" / "needle").resolve()))
            # the effective configuration a resume reloads names the same places, and the same fingerprint
            from infernix_eval.config import dump_config

            effective = root / "run" / "effective-config.yaml"
            effective.parent.mkdir()
            dump_config(config, effective)
            again = load_config(effective)
            self.assertEqual(again.suite("test").jobs[0].backend_args, args)
            self.assertEqual(again.fingerprint("test"), config.fingerprint("test"))

    def test_optional_key_is_resolved_only_from_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = BASE.replace(
                "max_concurrency: 2",
                "max_concurrency: 2\n    api_key_env: TEST_EVAL_KEY",
            )
            config = load_config(self.write(text.format(runs_dir=root / "runs"), root))
            old = os.environ.pop("TEST_EVAL_KEY", None)
            try:
                with self.assertRaisesRegex(ConfigError, "TEST_EVAL_KEY"):
                    resolve_target(config.target("api"))
                os.environ["TEST_EVAL_KEY"] = "sensitive-value"
                self.assertEqual(
                    resolve_target(config.target("api")).api_key, "sensitive-value"
                )
            finally:
                os.environ.pop("TEST_EVAL_KEY", None)
                if old is not None:
                    os.environ["TEST_EVAL_KEY"] = old


if __name__ == "__main__":
    unittest.main()
