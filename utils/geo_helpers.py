"""Geospatial helper functions."""

import math
from typing import Optional, Tuple, Union
import pandas as pd
import atexit
import json
from pathlib import Path
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim
from sklearn.metrics.pairwise import haversine_distances
from config import GEOCODE_DELAY_SECONDS, USER_AGENT_NOMINATIM
from utils.logger import setup_logger

_logger = setup_logger("geo_helpers")
_CACHE_PATH = Path("data/raw/geocode_cache.json")
_cache = {"reverse": {}, "forward": {}}
_unsaved = 0

if _CACHE_PATH.exists():
    try:
        _cache.update(json.loads(_CACHE_PATH.read_text(encoding="utf-8")))
    except Exception as e:
        _logger.warning(f"Cannot read geocode cache: {e}")


def save_geocode_cache() -> None:
    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _CACHE_PATH.write_text(
        json.dumps(_cache, ensure_ascii=False), encoding="utf-8"
    )


def _remember(kind: str, key: str, value) -> None:
    global _unsaved
    _cache[kind][key] = value
    _unsaved += 1
    if _unsaved >= 25:
        save_geocode_cache()
        _unsaved = 0


atexit.register(save_geocode_cache)


def to_float(value: Union[float, str, None]) -> Optional[float]:
    """
    Safely convert value to float.

    Args:
        value: Input value (could be float, string, or None)

    Returns:
        Float value or None if conversion fails
    """
    if value is None or pd.isna(value):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        value = value.replace(",", ".")
        try:
            return float(value)
        except ValueError:
            _logger.warning(f"Cannot convert '{value}' to float")
            return None

    return None


def calculate_distance_km(
    lat1: Union[float, str, None],
    lon1: Union[float, str, None],
    lat2: Union[float, str, None],
    lon2: Union[float, str, None],
) -> float:
    """
    Calculate Haversine distance between two points in kilometers.

    Args:
        lat1, lon1: First point coordinates
        lat2, lon2: Second point coordinates

    Returns:
        Distance in kilometers, or inf if any coordinate is invalid
    """
    lat1_f = to_float(lat1)
    lon1_f = to_float(lon1)
    lat2_f = to_float(lat2)
    lon2_f = to_float(lon2)

    if any(v is None for v in [lat1_f, lon1_f, lat2_f, lon2_f]):
        return float("inf")

    coords_1 = [math.radians(lat1_f), math.radians(lon1_f)]
    coords_2 = [math.radians(lat2_f), math.radians(lon2_f)]

    return haversine_distances([coords_1], [coords_2])[0][0] * 6371


def reverse_geocode(lat, lon, geolocator):
    lat_f = to_float(lat)
    lon_f = to_float(lon)
    if lat_f is None or lon_f is None:
        return None

    key = f"{lat_f:.6f},{lon_f:.6f}"
    if key in _cache["reverse"]:
        return _cache["reverse"][key]

    try:
        location = geolocator.reverse(f"{lat_f}, {lon_f}", language="ru")
        address = location.address if location else None
        _remember("reverse", key, address)
        return address
    except Exception as e:
        _logger.warning(f"Reverse geocoding failed for ({lat_f}, {lon_f}): {e}")
        return None


def forward_geocode(address, geolocator):
    key = (address or "").strip()
    if not key:
        return None, None
    if key in _cache["forward"]:
        lat, lon = _cache["forward"][key]
        return lat, lon

    try:
        location = geolocator.geocode(key, language="ru")
        result = (location.latitude, location.longitude) if location else (None, None)
        _remember("forward", key, list(result))
        return result
    except Exception as e:
        _logger.warning(f"Forward geocoding failed for '{address}': {e}")
        return None, None

def get_rate_limited_geocoder() -> Tuple[Nominatim, RateLimiter, RateLimiter]:
    geolocator = Nominatim(user_agent=USER_AGENT_NOMINATIM, timeout=10)

    reverse_rl = RateLimiter(
        lambda lat, lon: reverse_geocode(lat, lon, geolocator),
        min_delay_seconds=GEOCODE_DELAY_SECONDS,
    )
    forward_rl = RateLimiter(
        lambda addr: forward_geocode(addr, geolocator),
        min_delay_seconds=GEOCODE_DELAY_SECONDS,
    )

    def reverse_limiter(lat, lon):
        lat_f, lon_f = to_float(lat), to_float(lon)
        if lat_f is None or lon_f is None:
            return None
        key = f"{lat_f:.6f},{lon_f:.6f}"
        if key in _cache["reverse"]:
            return _cache["reverse"][key]
        return reverse_rl(lat, lon)

    def forward_limiter(addr):
        key = (addr or "").strip()
        if key in _cache["forward"]:
            lat, lon = _cache["forward"][key]
            return lat, lon
        return forward_rl(addr)

    return geolocator, reverse_limiter, forward_limiter