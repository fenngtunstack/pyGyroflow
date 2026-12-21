"""Abstract base class for all smoothing algorithms.

Port of Gyroflow's core/smoothing/mod.rs SmoothingAlgorithm trait.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from pygyroflow.types.time_types import TimeQuat

if TYPE_CHECKING:
    pass


def sample_frame_index(timestamp_us: float, fps: float) -> int:
    """Video frame a quaternion sample falls in.

    The smoothers' ``crate::frame_at_timestamp(*ts as f64 / 1000.0, fps)``:
    ``round(ts_ms * fps / 1000)`` on the MICROSECOND key. The port had
    dropped the second ``/ 1000``, so on a µs timeline every index was
    1000x the frame — past the end of the per-frame lists for all but t = 0,
    which left the max-zoom smoothing limit unapplied.

    Two details of the Rust original are kept on purpose:

    * ``f64::round`` halves away from zero, on both sides: round(0.5) is 1
      and round(-0.5) is -1. Python's ``round`` halves to even, which picks
      a different frame for the samples that land exactly between two (a
      200 Hz stream at 25 fps: 20 ms * 25 = 0.5).
    * The result is signed. A sample from before the first frame — a
      trimmed clip's preroll — gets a negative index, and upstream then
      casts it with ``i32 as usize``, which *wraps* it around to usize::MAX
      (integer casts wrap; only float casts saturate), so ``Vec::get``
      finds nothing and that sample takes no per-frame limit and no
      per-frame camera FOV. The callers keep a ``0 <= frame`` bound for
      exactly that; a bare Python negative index would raise IndexError or
      silently read from the end of the list instead.
    """
    frames = (timestamp_us / 1000.0) * (fps / 1000.0)
    magnitude = math.floor(abs(frames) + 0.5)
    return -magnitude if frames < 0 else magnitude


class SmoothingAlgorithm(ABC):
    """Abstract base for all smoothing algorithms.

    Each algorithm takes a TimeQuat (timestamp_us -> Quat64) and returns
    a smoothed TimeQuat. The compute_params argument carries keyframes,
    FOV data, trim ranges, etc.
    """

    @abstractmethod
    def get_name(self) -> str:
        """Return the display name of this algorithm."""

    @abstractmethod
    def get_parameters_json(self) -> list[dict]:
        """Return parameter descriptions for UI rendering.

        Each dict contains name, description, type, from, to, value, default, etc.
        """

    @abstractmethod
    def set_parameter(self, name: str, val: float) -> None:
        """Set a parameter value by name."""

    @abstractmethod
    def get_parameter(self, name: str) -> float:
        """Get a parameter value by name."""

    @abstractmethod
    def get_checksum(self) -> int:
        """Return a checksum of the current parameter configuration.

        Used to detect parameter changes and invalidate cached results.
        """

    @abstractmethod
    def smooth(
        self,
        quats: TimeQuat,
        duration_ms: float,
        compute_params: Any,
    ) -> TimeQuat:
        """Execute the smoothing algorithm.

        Args:
            quats: Input quaternion sequence (keys = microseconds).
            duration_ms: Total data duration in milliseconds.
            compute_params: Computation parameters (keyframes, FOV, etc.).

        Returns:
            Smoothed quaternion sequence with the same timestamps.
        """
