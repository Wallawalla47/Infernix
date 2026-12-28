"""Keep large offline transfers from retaining whole artifacts in Linux's page cache.

On non-POSIX platforms (Windows) the page-cache hints are unavailable, and the
absolute pread/pwrite primitives fall back to seek-based reads and writes. This
module is imported by every reader/writer/source before it touches a descriptor,
so the shims below are in place wherever they are needed.
"""

from __future__ import annotations

import os

IO_CHUNK_BYTES = 8 * 1024 * 1024
WRITEBACK_BYTES = 64 * 1024 * 1024
try:
    _PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")
except (AttributeError, ValueError):
    _PAGE_BYTES = 4096


# Windows descriptors default to text mode, which translates bytes; every descriptor these tools
# open for payload I/O must be binary.
O_BINARY = getattr(os, "O_BINARY", 0)


def _install_pread_pwrite() -> None:
    if hasattr(os, "pread") and hasattr(os, "pwrite"):
        return

    # Windows has no positional I/O in the os module. The tools use each descriptor from one
    # thread at a time, so a seek followed by unbuffered reads or writes is equivalent; the
    # descriptor must be binary (O_BINARY or tempfile.mkstemp).
    def pread(fd: int, length: int, offset: int) -> bytes:
        os.lseek(fd, offset, os.SEEK_SET)
        chunks = []
        remaining = length
        while remaining:
            data = os.read(fd, min(remaining, 1 << 30))
            if not data:
                break
            chunks.append(data)
            remaining -= len(data)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def pwrite(fd: int, data, offset: int) -> int:
        os.lseek(fd, offset, os.SEEK_SET)
        return os.write(fd, data)

    if not hasattr(os, "pread"):
        os.pread = pread
    if not hasattr(os, "pwrite"):
        os.pwrite = pwrite


_install_pread_pwrite()


def reserve(fd: int, size: int) -> None:
    """Give a new file its size. Its bytes read as zeros until they are written."""
    if os.name != "nt":
        os.ftruncate(fd, size)
        return
    # Python's ftruncate writes the zeros there, all of them: minutes for a large artifact. Windows itself only sets the
    # end, and fills what a write leaves out before it.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetFileInformationByHandle.restype = wintypes.BOOL
    end = ctypes.c_longlong(size)
    file_end_of_file_info = 6
    handle = msvcrt.get_osfhandle(fd)
    if not kernel32.SetFileInformationByHandle(handle, file_end_of_file_info, ctypes.byref(end), ctypes.sizeof(end)):
        raise ctypes.WinError(ctypes.get_last_error())


def discard_cached_pages(fd: int, offset: int = 0, count: int | None = None) -> None:
    """Advisory: a file system that does not support the hint (EOPNOTSUPP, EINVAL) just keeps its pages."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        if count is None:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        elif count > 0:
            begin = offset // _PAGE_BYTES * _PAGE_BYTES
            end = (offset + count + _PAGE_BYTES - 1) // _PAGE_BYTES * _PAGE_BYTES
            os.posix_fadvise(fd, begin, end - begin, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


class Writeback:
    """Bound dirty output across all open shards; release clean pages after writeback."""

    def __init__(self) -> None:
        self._bytes = 0
        self._fds: set[int] = set()

    def written(self, fd: int, count: int) -> None:
        self._fds.add(fd)
        self._bytes += count
        if self._bytes >= WRITEBACK_BYTES:
            self.flush()

    def flush(self) -> None:
        for fd in self._fds:
            (os.fdatasync if hasattr(os, "fdatasync") else os.fsync)(fd)
            discard_cached_pages(fd)
        self._fds.clear()
        self._bytes = 0
