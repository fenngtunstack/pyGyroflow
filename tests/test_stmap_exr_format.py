"""What the ST-map EXR file actually contains, and who wrote it.

Gyroflow's ST-map convention (stmap.rs, ``SpecificChannels::rgb``): R is the
source X over the width, G is ``1 - source Y / height``, B is unused (0).
This port built exactly that image in an array and handed it to OpenCV —
which writes channel 0 of an array to the file's *B* channel. The x map came
out in blue and red was all zero: a file that loads, has the right size, and
maps every pixel to the left edge. Nothing noticed, because the tests only
checked existence and dimensions.

OpenCV was also the only writer. The opencv-python 5.x wheels are built
without OpenEXR (``OpenEXR: NO`` in the build information), so on a fresh
install ``cv2.imwrite`` finds no EXR writer, the exporter fell through to
its NPZ fallback and no ``.exr`` appeared at all. PyAV's FFmpeg has the
``exr`` codec and is already a dependency; it is the second writer now.
OpenCV still goes first where it works — it writes ZIP, 0.2 MB for a 1080p
map against 16.8 MB for the best PyAV's encoder does (RLE at most).

The files are read back through PyAV, plane by plane, off the frame buffers.
"""

import io

import av
import numpy as np
import pytest

from pygyroflow.stabilization.compute_params import ComputeParams
from pygyroflow.stmap.exporter import STMapExporter

_W, _H = 37, 23  # deliberately not multiples of 4: plane rows are padded

try:
    av.codec.Codec("exr", "r")
    _EXR_DECODER = True
except Exception:  # pragma: no cover - depends on the PyAV build
    _EXR_DECODER = False

pytestmark = pytest.mark.skipif(
    not _EXR_DECODER, reason="this PyAV build has no EXR decoder"
)


def _identity_map(w=_W, h=_H):
    """``coord_map[y, x] = (x, y)``: every output pixel samples itself."""
    ys, xs = np.mgrid[0:h, 0:w]
    return np.stack([xs, ys], axis=-1).astype(np.float32)


def _expected_planes(coord_map):
    """The ST-map convention for *coord_map*, as (G, B, R) planes — PyAV's
    ``gbrpf32le`` plane order."""
    h, w = coord_map.shape[:2]
    red = coord_map[..., 0] / np.float32(w)
    green = np.float32(1.0) - coord_map[..., 1] / np.float32(h)
    blue = np.zeros((h, w), np.float32)
    return green, blue, red


def _read_planes(source):
    """(G, B, R) float32 planes straight off the decoded frame's buffers.

    A plane row is padded (``line_size >= width * 4``), so each buffer is
    reshaped by row and cropped, not read as one packed image.
    """
    with av.open(source) as container:
        for frame in container.decode(video=0):
            assert frame.format.name == "gbrpf32le"
            w, h = frame.width, frame.height
            return [
                np.frombuffer(plane, dtype="<f4").reshape(h, plane.line_size // 4)[:, :w].copy()
                for plane in frame.planes
            ]
    raise AssertionError("no frame decoded")


def _assert_stmap_planes(planes, coord_map):
    for got, want in zip(planes, _expected_planes(coord_map)):
        np.testing.assert_allclose(got, want, atol=1e-6)


def _exporter() -> STMapExporter:
    return STMapExporter(ComputeParams(width=_W, height=_H))


def _opencv_can_write_exr() -> bool:
    """Whether this OpenCV can encode EXR.

    Probed with the enabling flag set. An attempt *without* it leaves
    OpenCV's EXR codec disabled for the rest of the process, which would
    take the OpenCV writer down for every test that follows.
    """
    import cv2

    from pygyroflow.stmap.exporter import _with_opencv_exr

    try:
        ok, _buf = _with_opencv_exr(
            lambda: cv2.imencode(".exr", np.zeros((2, 2, 3), np.float32))
        )
    except Exception:
        return False
    return bool(ok)


class TestTheFileContents:
    def test_r_is_x_g_is_flipped_y_b_is_zero(self, tmp_path):
        out = tmp_path / "map.exr"
        _exporter()._write_exr(_identity_map(), str(out))

        assert out.exists()
        green, blue, red = _read_planes(str(out))
        want_green, want_blue, want_red = _expected_planes(_identity_map())
        np.testing.assert_allclose(red, want_red, atol=1e-6)
        np.testing.assert_allclose(green, want_green, atol=1e-6)
        assert blue.shape == (_H, _W) and np.all(blue == 0.0)

    def test_export_the_public_way_too(self, tmp_path):
        exporter = _exporter()
        coord_map = exporter.compute_undistort_map(0.0, 0, _W, _H)
        out = tmp_path / "map.exr"
        exporter.export(str(out), width=_W, height=_H)

        _assert_stmap_planes(_read_planes(str(out)), coord_map)

    def test_in_memory_bytes_hold_the_same_image(self):
        exporter = _exporter()
        coord_map = exporter.compute_undistort_map(0.0, 0, _W, _H)
        data = exporter.export_bytes(width=_W, height=_H)

        assert isinstance(data, bytes) and len(data) > 100
        _assert_stmap_planes(_read_planes(io.BytesIO(data)), coord_map)


class TestTwoWritersOneFile:
    """PyAV writes what OpenCV would have written — or stands in when it
    cannot (the opencv-python 5.x wheels have no EXR codec)."""

    @staticmethod
    def _disable_opencv(monkeypatch):
        def refuse(*_args, **_kwargs):
            raise RuntimeError("could not find a writer for the specified extension")

        monkeypatch.setattr(STMapExporter, "_write_exr_opencv", refuse)
        monkeypatch.setattr(STMapExporter, "_encode_exr_opencv_bytes", refuse)

    def test_pyav_alone_writes_a_usable_exr(self, tmp_path, monkeypatch):
        self._disable_opencv(monkeypatch)
        out = tmp_path / "map.exr"
        _exporter()._write_exr(_identity_map(), str(out))

        assert out.exists()
        assert not (tmp_path / "map.exr.npz").exists()  # no NPZ fallback needed
        _assert_stmap_planes(_read_planes(str(out)), _identity_map())

    def test_pyav_alone_encodes_in_memory(self, monkeypatch):
        self._disable_opencv(monkeypatch)
        exporter = _exporter()
        coord_map = exporter.compute_undistort_map(0.0, 0, _W, _H)

        data = exporter.export_bytes(width=_W, height=_H)

        _assert_stmap_planes(_read_planes(io.BytesIO(data)), coord_map)

    def test_npz_is_still_the_last_resort(self, tmp_path, monkeypatch):
        self._disable_opencv(monkeypatch)

        def no_av(*_args, **_kwargs):
            raise RuntimeError("no exr encoder")

        monkeypatch.setattr(STMapExporter, "_write_exr_pyav", no_av)
        monkeypatch.setattr(STMapExporter, "_encode_exr_pyav_bytes", no_av)
        out = tmp_path / "map.exr"
        _exporter()._write_exr(_identity_map(), str(out))

        assert not out.exists()
        assert (tmp_path / "map.exr.npz").exists()

    def test_opencv_is_preferred_and_pyav_stands_in(self, tmp_path, monkeypatch):
        """OpenCV writes ZIP (0.2 MB for 1080p) where it can, against 16.8 MB
        for the best PyAV's encoder does — so it goes first, and PyAV is
        tried only when OpenCV could not."""
        calls = []
        real = {
            "opencv": STMapExporter._write_exr_opencv,
            "pyav": STMapExporter._write_exr_pyav,
        }

        def spy(name):
            def run(image, path):
                calls.append(name)
                return real[name](image, path)

            return run

        # staticmethod(): the class attributes being replaced are static.
        monkeypatch.setattr(
            STMapExporter, "_write_exr_opencv", staticmethod(spy("opencv"))
        )
        monkeypatch.setattr(
            STMapExporter, "_write_exr_pyav", staticmethod(spy("pyav"))
        )
        out = tmp_path / "map.exr"

        _exporter()._write_exr(_identity_map(), str(out))

        assert out.exists()
        assert not (tmp_path / "map.exr.npz").exists()
        assert calls[0] == "opencv"
        expected = ["opencv"] if _opencv_can_write_exr() else ["opencv", "pyav"]
        assert calls == expected

    @pytest.mark.skipif(
        not _opencv_can_write_exr(), reason="this OpenCV build has no EXR writer"
    )
    def test_the_two_writers_agree_pixel_for_pixel(self, tmp_path):
        exporter = _exporter()
        image = exporter._build_exr_image(_identity_map())
        opencv_path = tmp_path / "opencv.exr"
        pyav_path = tmp_path / "pyav.exr"

        exporter._write_exr_opencv(image, str(opencv_path))
        exporter._write_exr_pyav(image, str(pyav_path))

        for from_opencv, from_pyav in zip(
            _read_planes(str(opencv_path)), _read_planes(str(pyav_path))
        ):
            np.testing.assert_array_equal(from_opencv, from_pyav)
