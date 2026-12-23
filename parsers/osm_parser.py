"""Parser for OpenStreetMap infrastructure data."""

import time
from pathlib import Path
from typing import Dict, List, Optional
import osmnx as ox
import pandas as pd
from config import OVERPASS_ENDPOINTS
from core.parser import BaseInfrastructureParser
from utils.geo_helpers import get_rate_limited_geocoder

ox.settings.requests_timeout = 600
ox.settings.max_query_area_size = 27_000_000_0000
ox.settings.use_cache = True
ox.settings.log_console = False
ox.settings.overpass_rate_limit = True

CACHE_DIR = Path("data/raw")

# name: (список групп тегов, геокодировать ли адреса через Nominatim)
CATEGORIES = {
    "banks": ([{"amenity": ["bank", "atm"]}], True),
    "retail": ([{"shop": ["supermarket", "convenience", "general"]}], True),
    "beauty": (
        [
            {
                "shop": ["beauty", "hairdresser", "massage"],
                "leisure": ["tanning_salon"],
            }
        ],
        True,
    ),
    "healthcare": (
        [{"amenity": ["hospital", "clinic", "doctors", "dentist", "pharmacy"]}],
        True,
    ),
    "education": (
        [{"amenity": ["school", "kindergarten", "college", "university"]}],
        False,
    ),
    "oil_gas": (
        [
            {"industrial": ["oil", "wellsite", "refinery", "natural_gas"]},
            {"man_made": ["petroleum_well", "oil_gas_separator"]},
        ],
        False,
    ),
    "energy": ([{"power": ["plant", "generator"]}], False),
    "industries": (
        [
            {"industrial": ["factory", "manufacturing"]},
            {"man_made": ["works"]},
            {"landuse": ["industrial"]},
        ],
        False,
    ),
    "companies": ([{"office": ["company", "government"]}], False),
}


class OSMParser(BaseInfrastructureParser):
    """Parser for OSM infrastructure objects by configurable categories."""

    def __init__(self, region: str = None):
        super().__init__("osm", region)
        self._current_endpoint_idx = 0
        ox.settings.overpass_url = OVERPASS_ENDPOINTS[0]

    def _switch_endpoint(self) -> None:
        """Switch to next Overpass endpoint on failure."""
        self._current_endpoint_idx = (self._current_endpoint_idx + 1) % len(
            OVERPASS_ENDPOINTS
        )
        new_endpoint = OVERPASS_ENDPOINTS[self._current_endpoint_idx]
        ox.settings.overpass_url = new_endpoint
        self.logger.warning(f"Switched to Overpass endpoint: {new_endpoint}")
        time.sleep(3)

    def _fetch_features(
        self,
        tags: Dict[str, List[str]],
        category: str,
        max_retries: int = len(OVERPASS_ENDPOINTS),
    ) -> Optional[pd.DataFrame]:
        """Fetch OSM features with retry and endpoint switching."""
        osm_place = self.region_config["osm_place"]

        for attempt in range(max_retries):
            try:
                self.logger.info(
                    f"Fetching {category} from {ox.settings.overpass_url}"
                )
                time.sleep(2)

                gdf = ox.features_from_place(osm_place, tags)

                if gdf.empty:
                    self.logger.warning(f"No {category} found")
                    return None

                gdf = gdf.reset_index()

                gdf["area_m2"] = gdf.to_crs("EPSG:6933").geometry.area.round(1)

                if "geometry" in gdf.columns:
                    coords = gdf.geometry.apply(self._get_coords)
                    gdf["lon"] = coords.apply(
                        lambda x: float(x[0]) if x[0] is not None else None
                    )
                    gdf["lat"] = coords.apply(
                        lambda x: float(x[1]) if x[1] is not None else None
                    )

                if "name" not in gdf.columns:
                    gdf["name"] = pd.NA
                if "brand" in gdf.columns:
                    gdf["name"] = gdf["name"].fillna(gdf["brand"])

                gdf["object_type"] = category

                gdf["lat"] = pd.to_numeric(gdf["lat"], errors="coerce")
                gdf["lon"] = pd.to_numeric(gdf["lon"], errors="coerce")

                self.logger.info(f"Found {len(gdf)} {category} objects")
                return gdf

            except Exception as e:
                self.logger.error(f"Attempt {attempt + 1} failed for {category}: {e}")
                if attempt < max_retries - 1 and "No matching features" not in str(e):
                    self._switch_endpoint()
                else:
                    return None
        return None

    @staticmethod
    def _get_coords(geometry) -> tuple:
        """Extract (lon, lat) from geometry."""
        if geometry.geom_type == "Point":
            return geometry.x, geometry.y
        point = geometry.representative_point()
        return point.x, point.y

    def _add_addresses(
        self, gdf: pd.DataFrame, max_items: Optional[int] = None
    ) -> pd.DataFrame:
        """Add address column via reverse geocoding."""
        if gdf is None or gdf.empty:
            return gdf

        if max_items:
            gdf = gdf.head(max_items).copy()

        self.logger.info(f"Geocoding {len(gdf)} addresses...")

        _, reverse_limiter, _ = get_rate_limited_geocoder()

        gdf["address"] = gdf.apply(
            lambda row: reverse_limiter(row["lat"], row["lon"]),
            axis=1,
        )

        found = gdf["address"].notna().sum()
        self.logger.info(f"Obtained {found} addresses")
        return gdf

    @staticmethod
    def _address_from_tags(df: pd.DataFrame) -> pd.Series:
        """Build address string from OSM addr:* tags when available."""

        def build(row):
            parts = []
            for col in ("addr:city", "addr:street", "addr:housenumber"):
                val = row.get(col)
                if val is not None and not pd.isna(val):
                    parts.append(str(val))
            return ", ".join(parts) if parts else None

        return df.apply(build, axis=1)

    def _build_category(
        self,
        name: str,
        tag_groups: List[Dict[str, List[str]]],
        geocode: bool,
        max_items: Optional[int],
    ) -> Optional[pd.DataFrame]:
        """Fetch all tag groups of one category and add addresses."""
        parts = []
        for tags in tag_groups:
            gdf = self._fetch_features(tags, name)
            if gdf is not None:
                parts.append(gdf)
        if not parts:
            return None

        df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["geometry"])
        if geocode:
            return self._add_addresses(df, max_items)
        df["address"] = self._address_from_tags(df)
        return df

    def _parse_impl(self, **kwargs) -> Dict[str, pd.DataFrame]:
        """
        Parse all categories from OSM (loads saved CSV if it exists).

        Returns:
            Dictionary: category name -> DataFrame
        """
        self.logger.info(f"Parsing OSM data for region: {self.region}")
        max_items = kwargs.get("max_addresses")
        result = {}

        for name, (tag_groups, geocode) in CATEGORIES.items():
            path = CACHE_DIR / f"{self.region}_{self.region}_{name}.csv"
            if path.exists():
                self.logger.info(f"Loading saved {name} from {path}")
                df = pd.read_csv(path)
            else:
                df = self._build_category(name, tag_groups, geocode, max_items)
                if df is not None:
                    self._save_intermediate(df, f"{self.region}_{name}.csv")
            if df is not None:
                result[name] = df

        return result