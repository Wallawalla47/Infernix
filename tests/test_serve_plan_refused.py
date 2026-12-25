"""`infernix-serve --plan FILE` when no plan can be made (IC-D238): FILE holds the error, not an earlier plan.

Usage: test_serve_plan_refused.py <infernix-serve>. No model and no GPU: every case is refused before either.
"""

import json
import pathlib
import subprocess
import sys
import tempfile


def main() -> int:
    server = sys.argv[1]
    failures = []
    earlier = '{"schema": 1, "fits": true}\n'
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)

        def run(*arguments):
            return subprocess.run(
                [server, *arguments], cwd=root, capture_output=True, text=True, timeout=60, check=False
            )

        def refused(name, *arguments, before=earlier):
            plan = root / "plan.json"
            if before is None:
                plan.unlink(missing_ok=True)
            else:
                plan.write_text(before, encoding="utf-8")
            result = run(*arguments)
            if result.returncode != 1:
                failures.append(f"{name}: exit {result.returncode}, not 1")
            try:
                report = json.loads(plan.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                failures.append(f"{name}: no plan report: {error}")
                return
            if report.get("schema") != 1 or not report.get("error") or "fits" in report:
                failures.append(f"{name}: the file holds {report}")

        refused("a missing artifact", "missing.infernix", "--plan", "plan.json")
        refused("a refused option value", "missing.infernix", "--plan", "plan.json", "--kv-dtype", "q9")
        refused("an unknown option", "missing.infernix", "--no-such-option", "--plan", "plan.json")
        refused("no earlier file", "missing.infernix", "--plan", "plan.json", before=None)
        refused("an empty file", "missing.infernix", "--plan", "plan.json", before="")
        (root / "serve.toml").write_text('plan = "plan.json"\n', encoding="utf-8")
        refused("--plan from a config file", "missing.infernix", "--config", "serve.toml")

        # A --plan that names something else (an artifact, a log) is never written over by a refusal.
        other = root / "other.bin"
        other.write_bytes(b"not a plan")
        run("missing.infernix", "--plan", "other.bin")
        if other.read_bytes() != b"not a plan":
            failures.append("a file that holds no plan was overwritten")

        # Standard output by name gets the error object too.
        result = run("missing.infernix", "--plan", "-")
        try:
            if not json.loads(result.stdout).get("error"):
                failures.append(f"--plan -: {result.stdout!r}")
        except ValueError:
            failures.append(f"--plan -: not JSON on standard output: {result.stdout!r}")

        # An option's value that reads `--plan` is not the option.
        value = root / "value.json"
        value.write_text(earlier, encoding="utf-8")
        run("missing.infernix", "--model-id", "--plan", "value.json")
        if value.read_text(encoding="utf-8") != earlier:
            failures.append("a value after a --model-id of '--plan' was taken as the plan file")

    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
