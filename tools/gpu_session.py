"""One GPU reservation for a complete test campaign, including its child processes.

    python -m tools.gpu_session -- command [arguments ...]

Wrap the outer driver of an ad hoc series, not each model invocation.
"""

import contextlib
import contextvars
import errno
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


def lock_path() -> Path:
    override = os.environ.get("INFERNIX_GPU_LOCK")
    if override:
        return Path(override).resolve()
    root = Path(__file__).resolve().parents[1]
    # A linked worktree's .git file points into the main checkout.
    if (root / ".git").is_file():
        common = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            text=True).strip()
        root = Path(common).parent
    return root / ".local" / "gpu" / "gpu.lock"


def _try_lock(path, *, shared=False):
    # Keep the inode. Deleting a file that another waiter has opened would
    # let a third session lock a different file at the same path.
    if os.name == "nt":
        import _winapi
        import msvcrt
        # Same exclusive open as the Windows batch jobs. The CRT maps
        # sharing violations and permission failures to the same errno.
        try:
            raw = _winapi.CreateFile(str(path), _winapi.GENERIC_READ if shared else _winapi.GENERIC_READ | _winapi.GENERIC_WRITE,
                                     1 if shared else 0, 0, 4, 0, 0)  # FILE_SHARE_READ / exclusive, OPEN_ALWAYS
        except OSError as error:
            if error.winerror == 32:
                return None
            raise
        if shared:
            return os.fdopen(msvcrt.open_osfhandle(raw, os.O_RDONLY), "rb")
        return os.fdopen(msvcrt.open_osfhandle(raw, os.O_RDWR), "r+b")
    import fcntl
    handle = path.open("a+b")
    try:
        fcntl.flock(handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    except OSError as error:
        handle.close()
        if error.errno in (errno.EACCES, errno.EAGAIN):
            return None
        raise
    return handle


def _owner_file(path):
    return path.with_name(path.name + ".owner")


_lease = contextvars.ContextVar("gpu_lease", default=None)


def _admit(path, token):
    # Serialize admission only. Every participant retains a shared OS lock
    # for its own lifetime. Even a killed leader cannot free a child's lock.
    gate = _try_lock(path.with_name(path.name + ".admission"))
    if gate is None:
        return None
    with gate:
        exclusive = _try_lock(path)
        marker = _owner_file(path)
        if exclusive is not None:
            # No live participants. Replace even a matching stale marker.
            with exclusive:
                marker.write_text(token, encoding="ascii")
        else:
            try:
                if marker.read_text(encoding="ascii") != token:
                    return None
            except FileNotFoundError:
                return None
        # A legacy exclusive owner still prevents entry regardless of marker.
        return _try_lock(path, shared=True)


@contextlib.contextmanager
def session(*, timeout=None, cancelled=lambda: False):
    """Acquire once in the outer runner. Its synchronous children share the reservation."""
    path = lock_path()
    previous = os.environ.get("INFERNIX_GPU_SESSION")
    token = previous or uuid.uuid4().hex
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = None if timeout is None else time.monotonic() + timeout
    handle = _admit(path, token)
    if handle is None:
        if timeout == 0:
            raise TimeoutError(f"lock is held: {path}")
        print(f"Waiting for the GPU ({path})", file=sys.stderr, flush=True)
        while handle is None:
            if cancelled():
                raise SystemExit(1)
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"lock is held: {path}")
            time.sleep(0.2)
            handle = _admit(path, token)
    with handle:
        current = _lease.set(handle)
        os.environ["INFERNIX_GPU_SESSION"] = token
        try:
            yield
        finally:
            _lease.reset(current)
            if previous is None:
                os.environ.pop("INFERNIX_GPU_SESSION", None)
            else:
                os.environ["INFERNIX_GPU_SESSION"] = previous
            # Leave the ID in place for surviving members. The next leader
            # must prove exclusive access before replacing it.


@contextlib.contextmanager
def child_options():
    """Pass the OS lease to a synchronous child, including native binaries."""
    handle = _lease.get()
    if handle is None:
        yield {}
    elif os.name != "nt":
        yield {"pass_fds": (handle.fileno(),)}
    else:
        import _winapi
        import msvcrt
        process = _winapi.GetCurrentProcess()
        duplicate = _winapi.DuplicateHandle(process, msvcrt.get_osfhandle(handle.fileno()), process,
                                            0, True, _winapi.DUPLICATE_SAME_ACCESS)
        try:
            startup = subprocess.STARTUPINFO()
            startup.lpAttributeList = {"handle_list": [duplicate]}
            yield {"startupinfo": startup}
        finally:
            _winapi.CloseHandle(duplicate)


def _hold_for_ctest(pid):
    # A fixture setup must return before CTest can start the selected tests.
    # Wait on the original CTest process, including on failure or interruption.
    if os.name == "nt":
        import _winapi
        owner = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)

        def done(timeout=0):
            return _winapi.WaitForSingleObject(owner, _winapi.INFINITE if timeout is None else 0) == 0
    else:
        import select
        owner = os.pidfd_open(pid)

        def done(timeout=0):
            return bool(select.select([owner], [], [], timeout)[0])

    with session(cancelled=done):
        print("ready", flush=True)
        done(None)


def _ctest_setup():
    holder = subprocess.Popen(
        [sys.executable, "-S", __file__, "--hold", str(os.getppid())],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        start_new_session=os.name != "nt", text=True)
    for line in holder.stdout:
        if line.strip() == "ready":
            return 0
        print(line, end="", flush=True)
    return holder.wait() or 1


def run(command):
    with session(), contextlib.ExitStack() as stack:
        with child_options() as options:
            child = stack.enter_context(subprocess.Popen(command, **options))
        try:
            return child.wait()
        except KeyboardInterrupt:
            # Ctrl+C reaches the child on the shared console too. Keep the
            # reservation through its cleanup. subprocess.call would kill it.
            child.wait()
            return 130


if __name__ == "__main__":
    if sys.argv[1:] == ["--ctest"]:
        sys.exit(_ctest_setup())
    if len(sys.argv) == 3 and sys.argv[1] == "--hold":
        _hold_for_ctest(int(sys.argv[2]))
    elif len(sys.argv) > 2 and sys.argv[1] == "--":
        sys.exit(run(sys.argv[2:]))
    else:
        sys.exit(__doc__)
