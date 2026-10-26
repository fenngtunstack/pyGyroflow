"""Best-effort system-sleep inhibition during renders.

Upstream (rendering/mod.rs:208-210) holds `keep_awake::inhibit_system` +
`inhibit_display` guards for the whole render. This port intentionally has
no hard dependency: each platform gets its native mechanism, and when none
is available the inhibitor degrades to a no-op instead of failing the
render — losing "the screen stayed on" never justifies losing the video.

- Windows: SetThreadExecutionState (ES_CONTINUOUS | system | display)
- macOS:  `caffeinate -ims` child process
- Linux:  org.freedesktop.ScreenSaver D-Bus Inhibit/UnInhibit via gdbus
          (session bus; no cookie -> no-op)

Every acquisition failure logs at debug and yields a None handle, so the
context manager is always safe to wrap a render with.
"""

from __future__ import annotations

import contextlib
import logging
import platform
import subprocess

log = logging.getLogger(__name__)

_INHIBIT_APP = "PyGyroFlow"


def _acquire_windows(reason: str):
    import ctypes

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ES_DISPLAY_REQUIRED = 0x00000002
    ctypes.windll.kernel32.SetThreadExecutionState(  # type: ignore[attr-defined]
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
    )
    return ("windows", None)


def _release_windows(handle):
    import ctypes

    ES_CONTINUOUS = 0x80000000
    ctypes.windll.kernel32.SetThreadExecutionState(  # type: ignore[attr-defined]
        ES_CONTINUOUS
    )


def _acquire_macos(reason: str):
    # -i prevent idle sleep, -m prevent disk sleep, -s prevent system sleep
    # on AC power; the child dies with us or at release, whichever first.
    proc = subprocess.Popen(
        ["caffeinate", "-ims"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return ("macos", proc)


def _release_macos(handle):
    kind, proc = handle
    if proc is not None and proc.poll() is None:
        proc.terminate()


def _acquire_linux(reason: str):
    # gdbus ships with any GLib-based desktop; on headless boxes this
    # raises and the inhibitor degrades to a no-op.
    out = subprocess.run(
        [
            "gdbus", "call", "--session",
            "--dest", "org.freedesktop.ScreenSaver",
            "--object-path", "/org/freedesktop/ScreenSaver",
            "--method", "org.freedesktop.ScreenSaver.Inhibit",
            _INHIBIT_APP, reason,
        ],
        capture_output=True, text=True, timeout=5,
        check=True,
    ).stdout
    # gdbus prints "(uint32 12345,)" — the cookie identifies the inhibitor.
    cookie = int(out.strip().strip("()").split(",")[0].split()[-1])
    return ("linux", cookie)


def _release_linux(handle):
    kind, cookie = handle
    if cookie is None:
        return
    subprocess.run(
        [
            "gdbus", "call", "--session",
            "--dest", "org.freedesktop.ScreenSaver",
            "--object-path", "/org/freedesktop/ScreenSaver",
            "--method", "org.freedesktop.ScreenSaver.UnInhibit",
            str(cookie),
        ],
        capture_output=True, text=True, timeout=5,
    )


_ACQUIRERS = {
    "Windows": (_acquire_windows, _release_windows),
    "Darwin": (_acquire_macos, _release_macos),
    "Linux": (_acquire_linux, _release_linux),
}


@contextlib.contextmanager
def inhibit(reason: str = "Rendering video"):
    """Hold a system+display sleep inhibitor for the duration of the block.

    Degrades to a no-op (debug log) when the platform mechanism is missing
    or refuses — renders on headless/locked-down machines must still work.
    """
    system = platform.system()
    acquired = None
    acquirer, releaser = _ACQUIRERS.get(system, (None, None))
    if acquirer is not None:
        try:
            acquired = acquirer(reason)
            log.debug("Sleep inhibition acquired (%s): %r", system, acquired)
        except Exception:
            log.debug("Sleep inhibition unavailable on %s", system, exc_info=True)
    else:
        log.debug("No sleep inhibitor known for %s", system)
    try:
        yield
    finally:
        if acquired is not None:
            try:
                releaser(acquired)
            except Exception:
                log.debug("Sleep inhibition release failed", exc_info=True)
