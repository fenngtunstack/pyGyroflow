"""Tests for LensProfile and LensProfileDatabase."""

import json
import os
import tempfile

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pygyroflow.lens import LensProfile, LensProfileDatabase
from pygyroflow.lens.database import _assign_profile_checksum


class TestLensProfile:
    def test_default_creation(self):
        p = LensProfile()
        assert p.name == ""
        assert p.camera_brand == ""
        assert len(p.camera_matrix) == 0
        assert len(p.distortion_coeffs) == 0

    def test_from_json_basic(self):
        data = {
            "name": "Test Camera",
            "camera_brand": "TestBrand",
            "camera_model": "TestModel",
            "calib_dimension": {"w": 1920, "h": 1080},
            "fps": 30.0,
            "camera_matrix": [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]],
            "distortion_coeffs": [-0.1, 0.02, 0.001, 0.0],
            "distortion_model": "opencv_fisheye",
            "global_shutter": True,
        }
        p = LensProfile.from_json(data)
        assert p.name == "Test Camera"
        assert p.camera_brand == "TestBrand"
        assert p.calib_dimension == {"w": 1920, "h": 1080}
        assert p.fps == 30.0
        assert len(p.camera_matrix) == 3
        assert p.distortion_coeffs[0] == -0.1
        assert p.global_shutter is True

    def test_get_camera_matrix(self):
        p = LensProfile()
        p.calib_dimension = {"w": 1920, "h": 1080}
        p.camera_matrix = [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]]
        mat = p.get_camera_matrix()
        assert mat.shape == (3, 3)
        assert_allclose(mat[0, 0], 1000.0)

    def test_get_camera_matrix_default(self):
        p = LensProfile()
        p.calib_dimension = {"w": 1920, "h": 1080}
        mat = p.get_camera_matrix()
        assert mat.shape == (3, 3)
        assert mat[0, 0] > 0  # Should have a valid focal length

    def test_get_distortion_coeffs_padded(self):
        p = LensProfile()
        p.distortion_coeffs = [-0.1, 0.02]
        coeffs = p.get_distortion_coeffs()
        assert len(coeffs) == 12
        assert coeffs[0] == -0.1
        assert coeffs[1] == 0.02
        assert coeffs[2] == 0.0

    def test_get_aspect_ratio(self):
        p = LensProfile()
        p.calib_dimension = {"w": 1920, "h": 1080}
        assert p.get_aspect_ratio() == "16:9"

    def test_get_size_str(self):
        p = LensProfile()
        p.calib_dimension = {"w": 1920, "h": 1080}
        assert p.get_size_str() == "1080p"

    def test_swapped(self):
        p = LensProfile()
        p.calib_dimension = {"w": 1920, "h": 1080}
        p.orig_dimension = {"w": 1920, "h": 1080}
        p.camera_matrix = [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]]

        swapped = p.swapped()
        assert swapped.calib_dimension["w"] == 1080
        assert swapped.calib_dimension["h"] == 1920

    def test_from_json_with_fisheye_params(self):
        data = {
            "name": "Fisheye Test",
            "fisheye_params": {
                "camera_matrix": [[800, 0, 640], [0, 800, 360], [0, 0, 1]],
                "distortion_coeffs": [-0.3, 0.1, 0.0, 0.0],
                "RMS_error": 0.5,
            },
        }
        p = LensProfile.from_json(data)
        assert p.camera_matrix[0][0] == 800
        assert p.distortion_coeffs[0] == -0.3
        assert p.rms_error == 0.5


class TestLensProfileDatabase:
    def test_empty_database(self):
        db = LensProfileDatabase()
        assert len(db) == 0
        assert not db.loaded

    def test_empty_search_returns_empty(self):
        db = LensProfileDatabase()
        results = db.search("GoPro")
        assert results == []

    def test_load_from_json_file(self):
        profile_data = {
            "name": "Test Profile",
            "camera_brand": "TestBrand",
            "camera_model": "TestModel",
            "calib_dimension": {"w": 1920, "h": 1080},
            "fps": 30.0,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_profile.json")
            with open(filepath, "w") as f:
                json.dump(profile_data, f)

            db = LensProfileDatabase()
            db.load_from_directory(tmpdir)

            assert len(db) > 0
            assert db.loaded

    def test_get_by_name(self):
        profile_data = {
            "name": "UniqueTestName",
            "calib_dimension": {"w": 1920, "h": 1080},
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test.json")
            with open(filepath, "w") as f:
                json.dump(profile_data, f)

            db = LensProfileDatabase()
            db.load_from_directory(tmpdir)

            result = db.get_by_name("UniqueTestName")
            assert result is not None
            assert result.name == "UniqueTestName"

    def test_search_finds_match(self):
        profile_data = {
            "name": "TestBrand TestModel 1080p",
            "camera_brand": "TestBrand",
            "camera_model": "TestModel",
            "calib_dimension": {"w": 1920, "h": 1080},
            "calibrated_by": "tester",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test.json")
            with open(filepath, "w") as f:
                json.dump(profile_data, f)

            db = LensProfileDatabase()
            db.load_from_directory(tmpdir)

            results = db.search("TestBrand")
            assert len(results) > 0


class TestProfileNamingAndSave:
    """C-16 remainder: canonical naming + save-to-file (lens_profile.rs)."""

    @staticmethod
    def _profile() -> LensProfile:
        p = LensProfile.from_json({
            "name": "whatever",
            "camera_brand": "GoPro",
            "camera_model": "HERO12",
            "lens_model": "Wide",
            "camera_setting": "4k 8:7",
            "calib_dimension": {"w": 1920, "h": 1080},
            "fps": 59.94,
            "camera_matrix": [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]],
            "distortion_coeffs": [-0.1, 0.02, 0.001, 0.0],
            "distortion_model": "opencv_fisheye",
        })
        return p

    def test_get_name_matches_upstream_format(self):
        name = self._profile().get_name()
        # lens_profile.rs:170: brand_model_lens_setting_size_aspect_WxH-fps
        assert name == "GoPro_HERO12_Wide_4k 8:7_1080p_16by9_1920x1080-59.94fps"

    def test_safe_filename_sanitizes_like_controller(self):
        p = self._profile()
        p.camera_setting = "a:b|c*d"
        safe = p.safe_filename()
        for ch in (":", "|", "*"):
            assert ch not in safe
        assert "a_b_c_d" in safe

    def test_note_fallback_when_no_setting(self):
        p = self._profile()
        p.camera_setting = ""
        p.note = "the note"
        assert "the note_" in p.get_name()

    def test_save_to_file_round_trips(self, tmp_path):
        p = self._profile()
        target = tmp_path / f"{p.safe_filename()}.json"
        payload = p.save_to_file(str(target))
        assert target.exists()
        assert json.loads(target.read_text(encoding="utf-8")) == json.loads(payload)
        # The written file loads back into an equal profile.
        p2 = LensProfile.from_json(json.loads(target.read_text(encoding="utf-8")))
        assert p2.camera_brand == "GoPro"
        assert p2.calib_dimension == {"w": 1920, "h": 1080}
        assert p2.get_name() == p.get_name()


class TestDatabaseSearchPriority:
    """C-17: swapped-aspect search tier + community ratings."""

    @staticmethod
    def _db_with(*profiles):
        db = LensProfileDatabase()
        for prof in profiles:
            _assign_profile_checksum(prof)
            db._insert(prof.identifier or prof.get_name(), prof)
        return db

    @staticmethod
    def _profile(identifier, w, h, brand="TestBrand", model=""):
        return LensProfile.from_json({
            "identifier": identifier,
            "camera_brand": brand,
            "camera_model": model,
            "lens_model": "Wide",
            "calib_dimension": {"w": w, "h": h},
            "fps": 30.0,
            "camera_matrix": [[1000, 0, w / 2], [0, 1000, h / 2], [0, 0, 1]],
            "distortion_coeffs": [-0.1, 0.02, 0.001, 0.0],
            "distortion_model": "opencv_fisheye",
        })

    def test_swapped_aspect_ranks_between_exact_and_other(self):
        exact = self._profile("exact", 1920, 1080, model="Exact")
        swapped = self._profile("swapped", 1080, 1920, model="Swapped")
        other = self._profile("other", 4000, 3000, model="Other")
        db = self._db_with(other, swapped, exact)

        # Landscape video: 16:9 exact, 9:16 swapped, 4:3 neither.
        results = db.search(
            "TestBrand", aspect_ratio=16 / 9, aspect_ratio_swapped=9 / 16)
        order = [p.identifier for p in results]
        assert order.index("exact") < order.index("swapped") < order.index("other")

    def test_no_swapped_argument_keeps_old_order(self):
        exact = self._profile("exact", 1920, 1080, model="Exact")
        swapped = self._profile("swapped", 1080, 1920, model="Swapped")
        db = self._db_with(swapped, exact)
        results = db.search("TestBrand", aspect_ratio=16 / 9)
        # Without a swapped query, ties fall to the display name.
        assert [p.identifier for p in results] == ["exact", "swapped"]


class TestProfileRatings:
    """C-17: set_profile_ratings mirrors lens_profile_database.rs:346-366."""

    @staticmethod
    def _db_with_checksums(*crcs):
        db = LensProfileDatabase()
        for i, crc in enumerate(crcs):
            prof = LensProfile.from_json({
                "identifier": f"prof{i}",
                "camera_brand": "TestBrand",
                "camera_model": f"M{i}",
                "lens_model": "Wide",
                "calib_dimension": {"w": 1920, "h": 1080},
                "fps": 30.0,
                "camera_matrix": [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]],
                "distortion_coeffs": [-0.1, 0.02, 0.001, 0.0],
                "distortion_model": "opencv_fisheye",
            })
            prof.checksum = crc
            db._insert(prof.identifier, prof)
        return db

    def test_ratings_applied_by_checksum(self):
        db = self._db_with_checksums("crc-a", "crc-b")
        db.set_profile_ratings('{"crc-a": [12, 3, 0.8]}')
        by_id = {p.identifier: p for _k, p in db.profiles}
        assert by_id["prof0"].rating == 0.8
        # Upstream assigns final_ratings.get(crc) — absent entry clears.
        assert by_id["prof1"].rating is None

    def test_malformed_json_is_ignored(self):
        db = self._db_with_checksums("crc-a")
        prof = db.profiles[0][1]
        prof.rating = 0.5
        db.set_profile_ratings("not json at all")
        assert prof.rating == 0.5
        # Valid JSON with a wrong-shaped entry: the ratings map ends up
        # empty, and upstream's unconditional final_ratings.get(crc) then
        # CLEARS checksummed profiles — mirrored, not "kept".
        db.set_profile_ratings('{"crc-a": "not-a-list"}')
        assert prof.rating is None

    def test_wrong_length_arrays_skipped(self):
        db = self._db_with_checksums("crc-a")
        db.set_profile_ratings('{"crc-a": [1, 2]}')
        assert db.profiles[0][1].rating is None
