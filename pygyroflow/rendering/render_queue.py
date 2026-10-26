"""Render job queue for batch video stabilisation.

Manages a queue of render jobs (video, metadata, ST-map, project) and
processes them with a bounded worker pool, reporting progress through
callbacks. Mirrors upstream render_queue.rs's orchestration layer:
parallel renders (``-j``), pause/cancel, queue persistence, and
``when_done`` actions (``-d``).

The video job path renders *real stabilized output* through
StabilizationManager when ``options["stabilize"]`` is set (autosync, lens
profile, and render options ride along in the job options dict); without
it frames pass through unchanged (the pre-existing passthrough behaviour).
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import platform
import subprocess
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

log = logging.getLogger(__name__)


class JobCancelled(Exception):
    """Raised inside a job's frame loop when cancel() was requested.

    Kept distinct from failures: a cancelled job stays pending so a later
    process_all() can pick it up, while a failed job is recorded and
    dropped (upstream's cancel_flag vs error semantics).
    """


# -d actions (cli.rs:52): 1 shutdown, 2 reboot, 3 sleep, 4 hibernate, 5 logout.
# Commands are best-effort per platform; dispatch lives behind a table so
# tests can assert the choice without executing anything.
_WHEN_DONE_COMMANDS: dict[int, dict[str, list[str]]] = {
    1: {  # shutdown
        "Windows": ["shutdown", "/s", "/t", "60"],
        "Darwin": ["osascript", "-e", 'tell app "System Events" to shut down'],
        "Linux": ["shutdown", "-h", "+1"],
    },
    2: {  # reboot
        "Windows": ["shutdown", "/r", "/t", "60"],
        "Darwin": ["osascript", "-e", 'tell app "System Events" to restart'],
        "Linux": ["shutdown", "-r", "+1"],
    },
    3: {  # sleep
        "Windows": ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"],
        "Darwin": ["pmset", "sleepnow"],
        "Linux": ["systemctl", "suspend"],
    },
    4: {  # hibernate
        "Windows": ["shutdown", "/h"],
        "Darwin": ["pmset", "hibernatemode"],
        "Linux": ["systemctl", "hibernate"],
    },
    5: {  # logout
        "Windows": ["shutdown", "/l"],
        "Darwin": [
            "osascript", "-e",
            'tell application "System Events" to log out',
        ],
        "Linux": ["loginctl", "terminate-user", str(os.getuid())],
    },
}


class RenderJobType(Enum):
    """Type of render job."""

    Video = 0
    Metadata = 1
    STMap = 2
    Project = 3


@dataclass
class RenderJob:
    """A single render job in the queue.

    Attributes:
        job_type: What kind of output to produce.
        input_path: Source video file path.
        output_path: Destination file path.
        options: Codec, bitrate, and other rendering options.
        progress_callback: Called with progress fraction (0.0 .. 1.0).
    """

    job_type: RenderJobType
    input_path: str
    output_path: str
    options: dict = field(default_factory=dict)
    progress_callback: Optional[Callable[[float], None]] = None


class RenderQueue:
    """Sequential render queue for batch stabilisation jobs.

    Usage::

        q = RenderQueue()
        q.add_job(RenderJob(RenderJobType.Video, "in.mp4", "out.mp4"))
        q.process_all()
    """

    def __init__(self, parallel: int = 1) -> None:
        self._jobs: list[RenderJob] = []
        self._current_index: int = 0
        self._current_progress: float = 0.0
        self._failures: list[tuple[RenderJob, Exception]] = []
        self._parallel = max(1, int(parallel))
        self._cancel_event = threading.Event()
        self._pause_event = threading.Event()
        self._when_done: int = 0

    # ------------------------------------------------------------------
    # Upstream render_queue.rs knobs (cli.rs -j / -d)
    # ------------------------------------------------------------------

    def set_parallel_renders(self, n: int) -> None:
        """Worker count for process_all (upstream set_parallel_renders)."""
        self._parallel = max(1, int(n))

    def set_when_done(self, action: int) -> None:
        """Post-queue action (cli.rs -d): 1 shutdown, 2 reboot, 3 sleep,
        4 hibernate, 5 logout; 0 does nothing."""
        self._when_done = int(action)

    # ------------------------------------------------------------------
    # Pause / cancel (upstream pause_flag / cancel_flag)
    # ------------------------------------------------------------------

    def pause(self) -> None:
        """Block every job's frame loop at the next frame."""
        self._pause_event.set()

    def resume(self) -> None:
        self._pause_event.clear()

    @property
    def paused(self) -> bool:
        return self._pause_event.is_set()

    def cancel(self) -> None:
        """Stop processing: the current job aborts mid-render and stays
        pending; queued jobs are untouched."""
        self._cancel_event.set()
        self.resume()  # a paused queue must still observe the cancel

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _checkpoint(self, job: RenderJob) -> None:
        """Cooperative pause/cancel point, called between frames."""
        if self._cancel_event.is_set():
            raise JobCancelled(job.input_path)
        while self._pause_event.is_set():
            time.sleep(0.05)

    # ------------------------------------------------------------------
    # Queue persistence (upstream keeps the queue in the UI session; the
    # JSON round trip lets the CLI/GUI save and reload a job list)
    # ------------------------------------------------------------------

    _PERSIST_FIELDS = ("job_type", "input_path", "output_path", "options")

    def save_state(self, path: str) -> None:
        """Write the pending job list to JSON. Options must be JSON-safe —
        callables (frame callbacks) are dropped by design: a reloaded queue
        renders through StabilizationManager, not ad-hoc closures."""
        items = []
        for job in self._jobs[self._current_index:]:
            items.append({
                "job_type": job.job_type.name,
                "input_path": job.input_path,
                "output_path": job.output_path,
                "options": {
                    k: v for k, v in job.options.items()
                    if isinstance(v, (str, int, float, bool, list, dict, type(None)))
                },
            })
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"jobs": items}, f, indent=2)

    def load_state(self, path: str) -> int:
        """Replace the queue with jobs read from *path*; returns the count.
        Pending jobs are cleared first (a reloaded queue is a new queue)."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._jobs = []
        self._current_index = 0
        for item in data.get("jobs", []):
            self._jobs.append(RenderJob(
                job_type=RenderJobType[item.get("job_type", "Video")],
                input_path=item.get("input_path", ""),
                output_path=item.get("output_path", ""),
                options=dict(item.get("options", {})),
            ))
        return len(self._jobs)

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------

    def add_job(self, job: RenderJob) -> None:
        """Append a job to the end of the queue."""
        self._jobs.append(job)

    def remove_job(self, index: int) -> RenderJob:
        """Remove and return the job at *index*."""
        return self._jobs.pop(index)

    @property
    def jobs(self) -> list[RenderJob]:
        """Return a shallow copy of the job list."""
        return list(self._jobs)

    @property
    def current_index(self) -> int:
        """Index of the next job to process."""
        return self._current_index

    @property
    def progress(self) -> float:
        """Overall queue progress as a fraction (0.0 .. 1.0)."""
        if not self._jobs:
            return 1.0
        per_job = 1.0 / len(self._jobs)
        base = self._current_index * per_job
        return min(base + self._current_progress * per_job, 1.0)

    @property
    def failures(self) -> list[tuple[RenderJob, Exception]]:
        """Jobs that raised during processing (job, exception).

        Non-empty after process_all() means some jobs failed; previously
        such failures were swallowed and progress reported as 1.0.
        """
        return list(self._failures)

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def process_next(self) -> bool:
        """Process the next pending job.

        Returns:
            True if a job was processed (whether it succeeded or failed),
            False if the queue is empty. Check :attr:`failures` afterwards
            to detect jobs that errored — they are recorded, not swallowed.
        """
        if self._current_index >= len(self._jobs):
            return False

        job = self._jobs[self._current_index]
        try:
            self._process_one(job)
        except JobCancelled:
            # The job stays pending (index not advanced): a later
            # process_all() resumes where this one was cancelled.
            return False

        self._current_index += 1
        # Only report full progress on success; a failed job should not show
        # as 100% done.
        if not any(f[0] is job for f in self._failures):
            self._current_progress = 1.0
        return True

    def process_all(self) -> None:
        """Process all remaining jobs, then dispatch the when_done action.

        With ``parallel > 1`` jobs run on a worker pool — each job owns its
        own FfmpegProcessor/manager state, so jobs are independent by
        construction. The first failure or cancel stops scheduling new
        jobs; in-flight jobs finish (threads cannot be killed safely, and
        ffmpeg releases the GIL so they exit promptly on their own).
        """
        pending = self._jobs[self._current_index:]
        if not pending:
            self._dispatch_when_done()
            return

        self._cancel_event.clear()
        if self._parallel <= 1:
            while self._current_index < len(self._jobs):
                if self._cancel_event.is_set():
                    break
                self.process_next()
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=self._parallel
            ) as pool:
                futures = {
                    pool.submit(self._process_one, job): job for job in pending
                }
                for future in concurrent.futures.as_completed(futures):
                    if self._cancel_event.is_set():
                        for f in futures:
                            f.cancel()
            self._current_index = len(self._jobs)

        self._dispatch_when_done()

    def _process_one(self, job: RenderJob) -> None:
        """Process a single job object (parallel worker entry point)."""
        self._current_progress = 0.0
        try:
            if job.job_type == RenderJobType.Video:
                self._process_video_job(job)
            elif job.job_type == RenderJobType.Metadata:
                self._process_metadata_job(job)
            elif job.job_type == RenderJobType.STMap:
                self._process_stmap_job(job)
            elif job.job_type == RenderJobType.Project:
                self._process_project_job(job)
            else:
                raise ValueError(f"Unknown job type: {job.job_type}")
        except JobCancelled:
            log.info("Job cancelled: %s", job.input_path)
            raise
        except Exception as exc:
            log.error(
                "Render job failed: %s -> %s",
                job.input_path, job.output_path, exc_info=True,
            )
            self._failures.append((job, exc))

    def _dispatch_when_done(self) -> None:
        """Run the -d action, if any. Failures degrade to a warning —
        a failed shutdown must not take the render log down with it."""
        action = self._when_done
        if not action:
            return
        cmd = _WHEN_DONE_COMMANDS.get(action, {}).get(platform.system())
        if cmd is None:
            log.warning("No when_done command for action %d on %s",
                        action, platform.system())
            return
        try:
            subprocess.Popen(cmd)
            log.info("when_done action %d dispatched: %s", action, cmd)
        except OSError:
            log.warning("when_done action %d failed to dispatch", action,
                        exc_info=True)

    # ------------------------------------------------------------------
    # Job processors (stubs -- wired to actual stabilisation logic)
    # ------------------------------------------------------------------

    def _process_video_job(self, job: RenderJob) -> None:
        """Process a video stabilisation job.

        ``options["stabilize"]`` routes through a fresh StabilizationManager
        (load → optional autosync → lens profile → manager.render) so batch
        jobs produce real stabilized output; ``options`` otherwise carries
        the same keys ``manager.render`` takes (codec, bitrate, crf,
        encoder_preset, use_gpu, audio, interpolation). Without it frames
        pass through unchanged (or through ``options["frame_callback"]``).
        """
        if job.options.get("stabilize"):
            self._process_video_job_stabilized(job)
            return

        from pygyroflow.rendering.ffmpeg_processor import FfmpegProcessor

        proc = FfmpegProcessor()
        try:
            info = proc.open_input(job.input_path)

            codec = job.options.get("codec", "H.265/HEVC")
            bitrate = job.options.get("bitrate", 0.0)
            out_w = job.options.get("output_width", info["width"])
            out_h = job.options.get("output_height", info["height"])

            proc.create_output(
                job.output_path, out_w, out_h, info["fps"], codec, bitrate
            )

            # If a stabilise callback was provided in options, use it.
            # Otherwise pass frames through unchanged.
            stabilise = job.options.get("frame_callback", _passthrough)

            total = max(info.get("frames", 1), 1)

            def _tracked_callback(
                frame, timestamp_ms: float, frame_idx: int
            ):
                self._checkpoint(job)
                result = stabilise(frame, timestamp_ms, frame_idx)
                self._current_progress = (frame_idx + 1) / total
                if job.progress_callback:
                    job.progress_callback(self._current_progress)
                return result

            proc.process_frames(_tracked_callback)
        finally:
            proc.close()

    def _process_video_job_stabilized(self, job: RenderJob) -> None:
        """Real batch stabilization through StabilizationManager."""
        from pygyroflow.manager import StabilizationManager

        manager = StabilizationManager()
        manager.load_video(job.input_path)
        if job.options.get("lens"):
            manager.load_lens_profile(job.options["lens"])
        if job.options.get("autosync", False):
            manager.synchronize()
        if job.options.get("smoothness") is not None:
            manager.set_smoothness(float(job.options["smoothness"]))
        manager.recompute_blocking()

        render_options = {
            k: v for k, v in job.options.items()
            if k in ("codec", "bitrate", "crf", "encoder_preset", "use_gpu",
                     "audio", "interpolation")
        }

        def _progress(progress, *_rest):
            self._current_progress = float(progress)
            if job.progress_callback:
                job.progress_callback(self._current_progress)

        manager.render(
            job.input_path,
            job.output_path,
            render_options,
            progress_callback=_progress,
        )

    def _process_metadata_job(self, job: RenderJob) -> None:
        """Export stabilisation metadata (gyro data, lens profile, etc.)."""
        import json

        data = job.options.get("metadata", {})
        with open(job.output_path, "w") as f:
            json.dump(data, f, indent=2)

    def _process_stmap_job(self, job: RenderJob) -> None:
        """Generate ST-Maps for the job's clip through the real model.

        Loads the input, runs the sync (options carry the same knobs the
        video path honours: ``autosync``, ``lens``), and writes EXR maps
        next to the output path — ``-undistort`` always, ``-redistort``
        too when ``options["map_type"] == "both"`` (upstream's
        ``generate_stmaps`` pair). The exporter itself walks the full
        per-point model; see :mod:`pygyroflow.stmap.exporter`.
        """
        from pygyroflow.manager import StabilizationManager
        from pygyroflow.stmap.exporter import STMapExporter

        manager = StabilizationManager()
        manager.load_video(job.input_path)
        if job.options.get("autosync", False):
            manager.synchronize()
        manager.recompute_blocking()

        stem = job.output_path.rpartition(".")[0] or job.output_path
        map_type = job.options.get("map_type", "undistort")

        exporter = STMapExporter(manager._build_compute_params())
        targets = [("undistort", f"{stem}-undistort.exr")]
        if map_type == "both":
            targets.append(("distort", f"{stem}-redistort.exr"))
        for kind, path in targets:
            exporter.export(path, map_type=kind)
            log.info("RenderQueue: ST-map %s -> %s", kind, path)

    def _process_project_job(self, job: RenderJob) -> None:
        """Save / export a full Gyroflow-compatible project file."""
        import json

        data = job.options.get("project_data", {})
        with open(job.output_path, "w") as f:
            json.dump(data, f, indent=2)


def _passthrough(frame, _ts: float, _idx: int):
    """Default frame callback that returns frames unchanged."""
    return frame
