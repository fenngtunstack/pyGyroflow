"""Telemetry module — gyro data extraction from video files.

Provides parse_telemetry_file(), the pure-Python parser for GoPro GPMF,
DJI, Sony, Insta360 and Gyroflow Protobuf telemetry. It is the only path:
the ``telemetry_parser_bridge`` scaffold that once sat in front of it was
never implemented and has been removed.
"""

from pygyroflow.telemetry.parser import parse_telemetry_file

__all__ = ["parse_telemetry_file"]
