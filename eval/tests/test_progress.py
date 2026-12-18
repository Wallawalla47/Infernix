import io
import logging
import tempfile
import threading
import time
import unittest
from pathlib import Path

from infernix_eval.events import EventSink, RunEvent
from infernix_eval.progress import ProgressRenderer


class NonTTY(io.StringIO):
    def isatty(self):
        return False


class ProgressTest(unittest.TestCase):
    def test_non_tty_prints_lifecycle_and_does_not_invent_total(self):
        stream = NonTTY()
        renderer = ProgressRenderer(enabled=True, heartbeat_seconds=60, stream=stream)
        renderer.handle(
            RunEvent(
                kind="job_start", run_id="r", job_id="j", phase="planning", completed=0
            )
        )
        renderer.handle(
            RunEvent(
                kind="progress", run_id="r", job_id="j", phase="inference", completed=1
            )
        )
        renderer.handle(
            RunEvent(
                kind="job_end", run_id="r", job_id="j", phase="reporting", completed=2
            )
        )
        renderer.close()
        output = stream.getvalue()
        self.assertIn("0/?", output)
        self.assertIn("2/?", output)
        self.assertNotIn("%", output)

    def test_heartbeat_runs_without_events_and_a_job_id_cannot_take_the_overall_slot(self):
        # DR-074, DR-075
        stream = NonTTY()
        renderer = ProgressRenderer(enabled=True, heartbeat_seconds=0.08, stream=stream)
        renderer.handle(RunEvent(kind="run_start", run_id="r", total=1, completed=0, unit="jobs"))
        renderer.handle(
            RunEvent(kind="job_start", run_id="r", job_id="__overall__", phase="planning", completed=0, total=5)
        )
        self.assertEqual(len(renderer._plain), 2)  # the run and the job named like its old sentinel
        time.sleep(0.5)  # the job stays silent: only the timer can report it
        renderer.close()
        lines = stream.getvalue().splitlines()
        silent = [line for line in lines if "[__overall__]" in line]
        self.assertGreaterEqual(len(silent), 3, lines)  # the start line and at least two heartbeats
        self.assertTrue(any("[overall]" in line for line in lines))
        beats = len(stream.getvalue().splitlines())
        time.sleep(0.3)
        self.assertEqual(len(stream.getvalue().splitlines()), beats)  # stopped with the renderer
        # a finished job is not reported again
        stream = NonTTY()
        renderer = ProgressRenderer(enabled=True, heartbeat_seconds=0.05, stream=stream)
        renderer.handle(RunEvent(kind="job_end", run_id="r", job_id="done", phase="reporting", completed=1))
        printed = len(stream.getvalue().splitlines())
        time.sleep(0.3)
        renderer.close()
        self.assertEqual(len(stream.getvalue().splitlines()), printed)

    def test_a_failing_renderer_does_not_fail_the_event(self):
        # DR-050
        class Broken:
            def handle(self, event):
                raise RuntimeError("terminal gone")

            def close(self):
                raise RuntimeError("still gone")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logger = logging.getLogger(f"broken-{id(self)}")
            logger.handlers.clear()
            logger.propagate = False
            sink = EventSink(root / "events.jsonl", logger, Broken())
            sink.emit(RunEvent(kind="job_end", run_id="r", job_id="j"))
            sink.emit(RunEvent(kind="run_end", run_id="r"))
            sink.close()
            self.assertEqual(len((root / "events.jsonl").read_text().splitlines()), 2)

    def test_a_disabled_renderer_stops_its_heartbeat(self):
        # RX-761
        stream = NonTTY()

        class FailsOnce(ProgressRenderer):
            def handle(self, event):
                super().handle(event)
                raise RuntimeError("display broke")

        with tempfile.TemporaryDirectory() as tmp:
            logger = logging.getLogger(f"disable-{id(self)}")
            logger.handlers.clear()
            logger.propagate = False
            renderer = FailsOnce(enabled=True, heartbeat_seconds=0.05, stream=stream)
            sink = EventSink(Path(tmp) / "events.jsonl", logger, renderer)
            sink.emit(RunEvent(kind="job_start", run_id="r", job_id="j", phase="planning", completed=0))
            time.sleep(0.1)
            lines = len(stream.getvalue().splitlines())
            time.sleep(0.4)
            self.assertEqual(len(stream.getvalue().splitlines()), lines)  # no stale progress after the failure
            self.assertIsNone(renderer._thread)
            sink.close()

    def test_close_is_bounded_while_a_display_write_blocks(self):
        # RX-762
        gate = threading.Event()

        class Blocking(NonTTY):
            def write(self, text):
                if "[j]" in text and self.armed:
                    entered.set()
                    gate.wait(30)
                return super().write(text)

            armed = False

        entered = threading.Event()
        stream = Blocking()
        renderer = ProgressRenderer(enabled=True, heartbeat_seconds=0.05, stream=stream)
        renderer.CLOSE_WAIT_SECONDS = 0.3
        renderer.handle(RunEvent(kind="job_start", run_id="r", job_id="j", phase="planning", completed=0))
        stream.armed = True
        try:
            self.assertTrue(entered.wait(5), "the heartbeat never wrote")
            closer = threading.Thread(target=renderer.close, daemon=True)
            closer.start()
            closer.join(5)
            self.assertFalse(closer.is_alive(), "close waited for the blocked display write")
        finally:
            gate.set()

    def test_event_artifacts_redact_known_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logger = logging.getLogger(f"redaction-{id(self)}")
            logger.handlers.clear()
            logger.propagate = False
            handler = logging.FileHandler(root / "run.log")
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            sink = EventSink(root / "events.jsonl", logger, secrets=["top-secret"])
            sink.emit(RunEvent(kind="warning", run_id="r", message="token=top-secret"))
            sink.close()
            handler.close()
            self.assertNotIn("top-secret", (root / "events.jsonl").read_text())
            self.assertNotIn("top-secret", (root / "run.log").read_text())


if __name__ == "__main__":
    unittest.main()
