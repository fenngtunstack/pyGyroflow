"""C-12 render queue orchestration: parallel, pause/cancel, persistence,
when_done dispatch, and the stabilize-through-manager video path."""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest


def _tiny_clip(path, frames=10, size=32):
    import av

    c = av.open(str(path), mode="w")
    s = c.add_stream("libx264", rate=30)
    s.width, s.height, s.pix_fmt = size, size, "yuv420p"
    for i in range(frames):
        img = np.full((size, size, 3), (i * 20 + 10) % 256, dtype=np.uint8)
        for pkt in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            c.mux(pkt)
    for pkt in s.encode(None):
        c.mux(pkt)
    c.close()


class TestParallelRenders:
    def test_parallel_processes_every_job(self, tmp_path):
        from pygyroflow.rendering.render_queue import (
            RenderJob,
            RenderJobType,
            RenderQueue,
        )

        q = RenderQueue()
        q.set_parallel_renders(2)
        outs = []
        for i in range(4):
            src = tmp_path / f"in{i}.mp4"
            _tiny_clip(src)
            out = tmp_path / f"out{i}.mp4"
            outs.append(out)
            q.add_job(RenderJob(RenderJobType.Video, str(src), str(out)))

        q.process_all()
        assert all(o.exists() and o.stat().st_size > 0 for o in outs)
        assert not q.failures
        assert q.current_index == 4


class TestPauseCancel:
    def test_cancel_aborts_and_job_stays_pending(self, tmp_path):
        from pygyroflow.rendering.render_queue import (
            RenderJob,
            RenderJobType,
            RenderQueue,
        )

        src = tmp_path / "in.mp4"
        _tiny_clip(src, frames=200)  # long enough to cancel mid-flight
        q = RenderQueue()
        job = RenderJob(
            RenderJobType.Video, str(src), str(tmp_path / "out.mp4"),
            options={"frame_callback": lambda f, t, i: (_ for _ in ()).throw(
                AssertionError("should not be reached"))},
        )
        # A callback that blocks until cancel: deterministic mid-flight abort
        # without racing the encode loop.
        gate = threading.Event()

        def block_until_cancel(frame, ts, idx):
            gate.set()
            q._cancel_event.wait(timeout=10)
            return frame

        job.options["frame_callback"] = block_until_cancel
        q.add_job(job)

        waiter = threading.Thread(target=q.process_all, daemon=True)
        waiter.start()
        assert gate.wait(timeout=10), "frame loop never started"
        q.cancel()
        waiter.join(timeout=15)
        assert not waiter.is_alive()
        assert q.cancelled
        # The cancelled job stays pending: index untouched, no failure record.
        assert q.current_index == 0
        assert not q.failures

    def test_pause_blocks_frames_until_resume(self, tmp_path):
        from pygyroflow.rendering.render_queue import (
            RenderJob,
            RenderJobType,
            RenderQueue,
        )

        src = tmp_path / "in.mp4"
        _tiny_clip(src, frames=6)
        q = RenderQueue()
        seen = []

        def record(frame, ts, idx):
            seen.append(idx)
            return frame

        q.add_job(RenderJob(
            RenderJobType.Video, str(src), str(tmp_path / "out.mp4"),
            options={"frame_callback": record},
        ))
        q.pause()
        worker = threading.Thread(target=q.process_next, daemon=True)
        worker.start()
        threading.Event().wait(0.5)
        n_while_paused = len(seen)
        q.resume()
        worker.join(timeout=15)
        assert not worker.is_alive()
        assert n_while_paused < len(seen)  # frames only flowed after resume
        assert seen == list(range(len(seen)))


class TestPersistence:
    def test_save_load_round_trip(self, tmp_path):
        from pygyroflow.rendering.render_queue import (
            RenderJob,
            RenderJobType,
            RenderQueue,
        )

        q = RenderQueue()
        q.add_job(RenderJob(
            RenderJobType.Video, "a.mp4", "b.mp4",
            options={"codec": "H.264/AVC", "crf": 22, "stabilize": True},
        ))
        q.add_job(RenderJob(RenderJobType.STMap, "c.mp4", "d"))
        path = tmp_path / "queue.json"
        q.save_state(str(path))

        q2 = RenderQueue()
        n = q2.load_state(str(path))
        assert n == 2
        jobs = q2.jobs
        assert jobs[0].job_type == RenderJobType.Video
        assert jobs[0].options["crf"] == 22
        assert jobs[0].options["stabilize"] is True
        assert jobs[1].job_type == RenderJobType.STMap

    def test_only_pending_jobs_persisted(self, tmp_path):
        from pygyroflow.rendering.render_queue import (
            RenderJob,
            RenderJobType,
            RenderQueue,
        )

        q = RenderQueue()
        q.add_job(RenderJob(RenderJobType.Video, "done.mp4", "x.mp4"))
        q.add_job(RenderJob(RenderJobType.Video, "pending.mp4", "y.mp4"))
        q.process_next()  # consumes the first job (passthrough render)
        path = tmp_path / "queue.json"
        q.save_state(str(path))
        data = json.loads(path.read_text())
        assert len(data["jobs"]) == 1
        assert data["jobs"][0]["input_path"] == "pending.mp4"


class TestWhenDone:
    def test_dispatch_table_covers_upstream_actions(self):
        from pygyroflow.rendering.render_queue import _WHEN_DONE_COMMANDS

        # cli.rs -d: 1 shutdown, 2 reboot, 3 sleep, 4 hibernate, 5 logout
        for action in (1, 2, 3, 4, 5):
            cmds = _WHEN_DONE_COMMANDS[action]
            assert set(cmds) >= {"Windows", "Darwin", "Linux"}, action
            assert all(c for c in cmds.values())

    def test_dispatch_runs_the_platform_command(self, monkeypatch):
        import platform

        from pygyroflow.rendering.render_queue import RenderQueue

        spawned = []
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        import pygyroflow.rendering.render_queue as rq

        monkeypatch.setattr(
            rq.subprocess, "Popen", lambda cmd: spawned.append(cmd))
        q = RenderQueue()
        q.set_when_done(3)  # sleep
        q._dispatch_when_done()
        assert spawned == [["systemctl", "suspend"]]

    def test_zero_action_dispatches_nothing(self, monkeypatch):
        from pygyroflow.rendering.render_queue import RenderQueue
        import pygyroflow.rendering.render_queue as rq

        spawned = []
        monkeypatch.setattr(rq.subprocess, "Popen", lambda cmd: spawned.append(cmd))
        q = RenderQueue()
        q._dispatch_when_done()
        assert spawned == []


class TestStabilizedVideoJob:
    def test_stabilize_option_renders_stabilized_output(self, tmp_path):
        """The stabilize path must produce a REAL output file through
        manager.render — the batch queue is not a passthrough."""
        from pygyroflow.rendering.render_queue import (
            RenderJob,
            RenderJobType,
            RenderQueue,
        )

        src = tmp_path / "in.mp4"
        _tiny_clip(src, frames=8)
        out = tmp_path / "stab.mp4"
        q = RenderQueue()
        q.add_job(RenderJob(
            RenderJobType.Video, str(src), str(out),
            options={"stabilize": True, "codec": "H.264/AVC"},
        ))
        q.process_all()
        assert not q.failures, q.failures
        assert out.exists() and out.stat().st_size > 0
