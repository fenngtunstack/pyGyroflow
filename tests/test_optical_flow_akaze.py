"""Where the AKAZE detector comes from depends on the OpenCV build.

* OpenCV 4.x: ``cv2.AKAZE_create``.
* OpenCV 5: AKAZE moved into ``xfeatures2d``, which only the contrib wheel
  ships. The plain ``opencv-python`` 5.x wheel has no AKAZE at all
  (``AttributeError: module 'cv2' has no attribute 'AKAZE_create'``).

The detector used to call the 4.x name outright, so on a fresh install
selecting ``of_method`` 0 did not fail with "unavailable" — it blew up with
an AttributeError from inside OpenCV's bindings. These tests fake each
layout by editing what ``cv2`` exposes; no footage or OpenCV features are
needed.
"""

import types

import cv2
import pytest

from pygyroflow.synchronization.optical_flow import akaze


def test_uses_the_top_level_factory_where_opencv_has_one(monkeypatch):
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return "detector"

    monkeypatch.setattr(cv2, "AKAZE_create", factory, raising=False)
    monkeypatch.delattr(cv2, "xfeatures2d", raising=False)

    assert akaze._akaze_create(threshold=0.5, max_points=7) == "detector"
    assert calls == [{"threshold": 0.5, "max_points": 7}]


def test_falls_back_to_xfeatures2d_as_in_opencv_5_contrib(monkeypatch):
    monkeypatch.delattr(cv2, "AKAZE_create", raising=False)
    contrib = types.ModuleType("cv2.xfeatures2d")
    contrib.AKAZE_create = lambda **kwargs: "detector-from-contrib"
    monkeypatch.setattr(cv2, "xfeatures2d", contrib, raising=False)

    assert akaze._akaze_create(threshold=0.5) == "detector-from-contrib"


def test_says_what_is_missing_when_the_build_has_no_akaze(monkeypatch):
    monkeypatch.delattr(cv2, "AKAZE_create", raising=False)
    monkeypatch.delattr(cv2, "xfeatures2d", raising=False)

    with pytest.raises(akaze.AKAZEUnavailable, match="AKAZE") as exc:
        akaze._akaze_create()
    # and where to get it
    assert "opencv-contrib-python" in str(exc.value)


def test_the_missing_feature_error_is_still_an_import_error():
    # Code that catches ImportError for "optional dependency" keeps working.
    assert issubclass(akaze.AKAZEUnavailable, ImportError)


def test_the_detector_reports_a_missing_akaze_build(monkeypatch):
    monkeypatch.delattr(cv2, "AKAZE_create", raising=False)
    monkeypatch.delattr(cv2, "xfeatures2d", raising=False)

    with pytest.raises(akaze.AKAZEUnavailable, match="opencv-contrib-python"):
        akaze.AKazeDetector()


def test_create_detector_passes_that_error_through(monkeypatch):
    from pygyroflow.synchronization import OF_METHOD_MAP, create_detector

    monkeypatch.delattr(cv2, "AKAZE_create", raising=False)
    monkeypatch.delattr(cv2, "xfeatures2d", raising=False)
    akaze_method = next(
        name for name, cls in OF_METHOD_MAP.items() if cls is akaze.AKazeDetector
    )

    with pytest.raises(akaze.AKAZEUnavailable, match="AKAZE"):
        create_detector(akaze_method)


def test_on_this_opencv_the_detector_can_be_built_or_explains_why():
    """The real ``cv2``: either it works, or the error is the clear one."""
    try:
        akaze.AKazeDetector()
    except akaze.AKAZEUnavailable as exc:
        assert "AKAZE" in str(exc) and "opencv-contrib-python" in str(exc)
