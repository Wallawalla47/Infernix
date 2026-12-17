"""Shell wrappers driven with stub commands: no server, model, GPU or socket is used."""

import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def find_bash() -> str | None:
    for candidate in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
    ):
        if os.path.exists(candidate):
            return candidate
    found = shutil.which("bash")
    if found and "system32" not in found.lower():
        return found
    return None


BASH = find_bash()


def write_executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    path.chmod(0o755)


def copy_script(source: Path, destination: Path) -> None:
    # Working trees may check shell scripts out with CRLF; bash needs LF.
    write_executable(destination, source.read_text(encoding="utf-8"))


def posix(path: Path) -> str:
    return str(path).replace("\\", "/")


def bash_command(stubs: Path, script: Path, args: list[str]) -> list[str]:
    # Git Bash puts its own /mingw64/bin ahead of the inherited PATH and has no
    # `ulimit -l`, so the stub directory is prepended and `ulimit` replaced from inside.
    prologue = 'ulimit() { :; }; export -f ulimit; PATH="$(cygpath -u "$1" 2>/dev/null || echo "$1"):$PATH"; shift; exec bash "$@"'
    return [BASH, "-c", prologue, "wrapper", posix(stubs), posix(script), *args]


@unittest.skipIf(BASH is None, "bash is not available")
class ServerWrapperTest(unittest.TestCase):
    """RX-214: only the server child the wrapper started, listening on its own port, counts as ready."""

    WRAPPERS = (
        ("run_qwen3_8_27b_nvfp4_reasoning.sh", "qwen3_8_27b_nvfp4.ninfer",
         "qwen3_8_27b_nvfp4_reasoning.yaml", ["text"]),
        ("run_qwen3_8_27b_groupwise_reasoning.sh", "qwen3_8_27b.ninfer",
         "qwen3_8_27b_groupwise_reasoning.yaml", ["text"]),
        ("run_qwen3_8_27b_nvfp4_gpqa_budgets.sh", "qwen3_8_27b_nvfp4.ninfer",
         "qwen3_8_27b_nvfp4_gpqa_budgets.yaml", ["8k"]),
    )

    DEAD = "#!/usr/bin/env bash\nsleep 0.3\nexit 17\n"
    # Alive for a while but never listening, then gone.
    UNBOUND = "#!/usr/bin/env bash\nsleep 3\nexit 17\n"
    # Listens on the port it is given until the wrapper stops it.
    LISTENING = """#!/usr/bin/env bash
port=""
while [ $# -gt 0 ]; do if [ "$1" = "--port" ]; then port="$2"; fi; shift; done
echo "listening on http://127.0.0.1:${port} | model qwen3.8-27b | auth disabled"
exec sleep 30
"""

    def run_wrapper(self, script, artifact, config, args, server=DEAD):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            stubs = root / "stubs"
            marker = root / "eval-ran"
            copy_script(REPO / "eval" / script, repo / "eval" / script)
            write_executable(repo / "build" / "apps" / "infernix-serve", server)
            copy_script(REPO / "eval" / "serve_child.sh", repo / "eval" / "serve_child.sh")
            (repo / "out").mkdir()
            (repo / "out" / artifact).write_text("x")
            (repo / "eval" / "configs").mkdir()
            (repo / "eval" / "configs" / config).write_text(
                "endpoint:\n    base_url: http://127.0.0.1:18080/v1\n")
            # The evaluation records the config it was given.
            write_executable(repo / "eval" / ".venv" / "bin" / "python", f"""#!/usr/bin/env bash
while [ $# -gt 0 ]; do if [ "$1" = "--config" ]; then cat "$2" >> "{posix(marker)}"; fi; shift; done
echo ran >> "{posix(marker)}"
""")
            # curl: nothing listens at the pre-start check; afterwards "another
            # listener" answers /health 2xx, slowly enough for the child to have died.
            write_executable(stubs / "curl", f"""#!/usr/bin/env bash
n="{posix(root)}/curl-count"
count=$(cat "$n" 2>/dev/null || echo 0)
echo $((count + 1)) > "$n"
if [ "$count" -eq 0 ]; then exit 22; fi
sleep 1
exit 0
""")
            done = subprocess.run(
                bash_command(stubs, repo / "eval" / script, args),
                capture_output=True, text=True, timeout=60,
            )
            return done, marker.read_text() if marker.exists() else None

    def test_exited_server_with_foreign_healthy_listener_is_not_ready(self):
        for script, artifact, config, args in self.WRAPPERS:
            with self.subTest(script=script):
                done, ran = self.run_wrapper(script, artifact, config, args)
                self.assertIsNone(ran, "evaluation ran against a listener that is not our server")
                self.assertNotEqual(done.returncode, 0, done.stderr)
                self.assertIn("exited before becoming ready", done.stderr)

    def test_live_server_that_never_listens_is_not_ready(self):
        for script, artifact, config, args in self.WRAPPERS:
            with self.subTest(script=script):
                done, ran = self.run_wrapper(script, artifact, config, args, server=self.UNBOUND)
                self.assertIsNone(ran, "evaluation ran while our server was not listening")
                self.assertNotEqual(done.returncode, 0, done.stderr)
                self.assertIn("exited before becoming ready", done.stderr)

    def test_evaluation_targets_the_servers_own_port(self):
        for script, artifact, config, args in self.WRAPPERS:
            with self.subTest(script=script):
                done, ran = self.run_wrapper(script, artifact, config, args, server=self.LISTENING)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIsNotNone(ran, done.stderr)
                self.assertNotIn(":18080", ran)
                self.assertRegex(ran, r"base_url: http://127\.0\.0\.1:\d+/v1")


@unittest.skipIf(BASH is None, "bash is not available")
class ServeChildHelpersTest(unittest.TestCase):
    """DR-605..608, RX-653: the wrapper helpers' refusals and deadlines, driven by stub commands."""

    def run_snippet(self, root: Path, body: str, stubs: Path | None = None, timeout=60):
        stubs = stubs or (root / "stubs")
        stubs.mkdir(exist_ok=True)
        copy_script(REPO / "eval" / "serve_child.sh", root / "serve_child.sh")
        script = root / "snippet.sh"
        write_executable(script, f'source "{posix(root)}/serve_child.sh"\n{body}\n')
        started = time.monotonic()
        done = subprocess.run(bash_command(stubs, script, []), capture_output=True, text=True, timeout=timeout)
        return done, time.monotonic() - started

    def test_the_private_config_names_the_new_port_or_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "good.yaml"
            good.write_text("a:\n  base_url: http://127.0.0.1:18080/v1\nb: http://127.0.0.1:18080/x\n")
            moved = root / "moved.yaml"
            moved.write_text("a:\n  base_url: http://localhost:18080/v1\n")
            done, _ = self.run_snippet(root, f'private_config "{posix(good)}" 24680 "{posix(root)}/out.yaml"')
            self.assertEqual(done.returncode, 0, done.stderr)
            text = (root / "out.yaml").read_text()
            self.assertEqual(text.count("127.0.0.1:24680"), 2)
            self.assertNotIn("18080", text)
            done, _ = self.run_snippet(root, f'private_config "{posix(moved)}" 24680 "{posix(root)}/out2.yaml"')
            self.assertEqual(done.returncode, 1)
            self.assertIn("names no http://127.0.0.1:18080 endpoint", done.stderr)

    def test_readiness_is_an_elapsed_deadline_not_a_count_of_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stubs = root / "stubs"
            # /health answers after its probe's whole 2 s limit with a failure: ten attempts of three seconds in
            # the old counting, which took thirty seconds for a ten second wait
            write_executable(stubs / "curl", "#!/usr/bin/env bash\nsleep 2\nexit 22\n")
            (root / "server.log").write_text("listening on http://127.0.0.1:24681 | model\n")
            body = (
                "sleep 60 &\nchild=$!\n"
                f'(wait_server_ready "$child" "{posix(root)}/server.log" 24681 5) || true\n'  # it ends its shell
                'kill "$child" 2>/dev/null || true\n'
            )
            done, elapsed = self.run_snippet(root, body, stubs)
            self.assertIn("did not become ready within 5 seconds", done.stderr)
            self.assertLess(elapsed, 5 + 6, f"waited {elapsed:.1f} s for a 5 s deadline")

    def test_a_server_that_ignores_sigterm_is_killed_after_the_grace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body = (
                "bash -c 'trap \"\" TERM; while true; do sleep 1; done' &\nchild=$!\nsleep 1\n"
                "stop_server_child \"$child\" 2\n"
                'if kill -0 "$child" 2>/dev/null; then echo STILL-RUNNING; else echo GONE; fi\n'
            )
            done, elapsed = self.run_snippet(root, body, timeout=40)
            self.assertIn("GONE", done.stdout, done.stderr)
            self.assertLess(elapsed, 15)

    def test_a_tier_list_is_checked_before_any_server_starts(self):
        for tiers in (["8k", "bogus"], ["8k", "8k"]):
            with self.subTest(tiers=tiers):
                done, ran = ServerWrapperTest().run_wrapper(
                    "run_qwen3_8_27b_nvfp4_gpqa_budgets.sh", "qwen3_8_27b_nvfp4.ninfer",
                    "qwen3_8_27b_nvfp4_gpqa_budgets.yaml", tiers, server=ServerWrapperTest.LISTENING)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertNotIn("starting tier", done.stdout)
                self.assertNotIn("campaign output", done.stdout)
                self.assertIsNone(ran)


@unittest.skipIf(BASH is None, "bash is not available")
class M0ProbeTest(unittest.TestCase):
    """RX-219: the PCIe-under-load result is published only if its load worker succeeded."""

    def run_m0(self, worker_script: str):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            stubs = root / "stubs"
            out = work / "out"
            script = work / "tools" / "flash_next_probe" / "run_m0.sh"
            copy_script(REPO / "tools" / "flash_next_probe" / "run_m0.sh", script)
            write_executable(work / "build" / "tests" / "infernix_flash_next_host_probe",
                             "#!/usr/bin/env bash\necho host\n")
            (work / "ckpt").mkdir()
            (work / "nvme.bin").write_text("x")
            noop = "#!/usr/bin/env bash\nexit 0\n"
            for name in ("cmake", "lscpu", "grep", "cat", "sudo", "nvidia-smi"):
                write_executable(stubs / name, noop if name != "nvidia-smi"
                                 else "#!/usr/bin/env bash\necho gen5,x16,9000\n")
            # g++ and nvcc write a script at -o; the GPU probe's `copy` mode is the load worker.
            builder = """#!/usr/bin/env bash
while [ $# -gt 0 ]; do if [ "$1" = "-o" ]; then out="$2"; fi; shift; done
case "$out" in
*gpu_probe) printf '%s\\n' '#!/usr/bin/env bash' 'if [ "${1:-}" = copy ]; then' @WORKER@ 'fi' 'echo gpu' > "$out";;
*) printf '%s\\n' '#!/usr/bin/env bash' 'echo nvme' > "$out";;
esac
chmod +x "$out"
""".replace("@WORKER@", repr(worker_script))
            write_executable(stubs / "g++", builder)
            write_executable(stubs / "nvcc", builder)
            python = stubs / "py"
            write_executable(python, "#!/usr/bin/env bash\nexit 0\n")
            env = dict(os.environ)
            env["PYTHON"] = posix(python)
            done = subprocess.run(
                bash_command(
                    stubs, script, [posix(work / "ckpt"), posix(work / "nvme.bin"), posix(out)]
                ),
                cwd=work, env=env, capture_output=True, text=True, timeout=60,
            )
            return done, (out / "pcie_under_load.txt").exists()

    def test_load_worker_that_fails_before_sampling_is_not_published(self):
        done, published = self.run_m0("exit 17")
        self.assertNotEqual(done.returncode, 0, done.stdout)
        self.assertFalse(published)

    def test_load_worker_that_fails_after_sampling_is_not_published(self):
        done, published = self.run_m0("sleep 2; exit 17")
        self.assertNotEqual(done.returncode, 0, done.stdout)
        self.assertFalse(published)

    def test_successful_load_worker_publishes_the_sample(self):
        done, published = self.run_m0("sleep 2; exit 0")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(published)


if __name__ == "__main__":
    unittest.main()
