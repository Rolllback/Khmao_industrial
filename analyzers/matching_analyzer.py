"""Analyzer for matching vacancies with infrastructure objects."""

from typing import Dict
import numpy as np
import pandas as pd
from core.analyzer import BaseAnalyzer
from utils.geo_helpers import to_float
from utils.text_helpers import extract_city_from_address, extract_employer_base_name


class MatchingAnalyzer(BaseAnalyzer):
    """Match vacancies to infrastructure objects by name and distance."""

    TYPE_PRIORITY = {
        "bank": 0,
        "healthcare": 1,
        "education": 2,
        "retail": 3,
        "beauty": 4,
        "industry": 5,
        "oil_gas": 6,
        "energy": 7,
        "company": 8,
    }

    def __init__(self, max_distance_km: float = 0.1, region: str = None):
        super().__init__("matching")
        self.max_distance_km = max_distance_km
        self.region = region

    @staticmethod
    def _haversine_km(lat1, lon1, lat2, lon2):
        lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
        a = (
            np.sin((lat2 - lat1) / 2) ** 2
            + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        )
        return 6371.0088 * 2 * np.arcsin(np.sqrt(a))

    def _match_vacancies_to_objects(
        self,
        vacancies: pd.DataFrame,
        objects_df: pd.DataFrame,
        object_type: str,
    ) -> pd.DataFrame:
        """Match vacancies to one type of objects: names first, then distance."""
        if vacancies.empty or objects_df.empty:
            return pd.DataFrame()

        cache = {}

        def base(name):
            if name is None or pd.isna(name):
                return ""
            if name not in cache:
                cache[name] = extract_employer_base_name(name).lower()
            return cache[name]

        v = vacancies.copy()
        v["lat"] = pd.to_numeric(v["lat"], errors="coerce")
        v["lon"] = pd.to_numeric(v["lon"], errors="coerce")
        v = v.dropna(subset=["lat", "lon"]).copy()
        v["_base"] = v["employer_name"].map(base)
        v = v[v["_base"] != ""]

        o = objects_df.copy()
        o["lat"] = pd.to_numeric(o["lat"], errors="coerce")
        o["lon"] = pd.to_numeric(o["lon"], errors="coerce")
        o = o.dropna(subset=["lat", "lon", "name"]).reset_index(drop=True)
        o["_base"] = o["name"].map(base)
        o = o[o["_base"] != ""].reset_index(drop=True)

        if v.empty or o.empty:
            self.logger.info(f"Matched 0 vacancies to {object_type}")
            return pd.DataFrame()

        obj_groups = {
            b: idx.to_numpy() for b, idx in o.groupby("_base").groups.items()
        }
        obj_bases = list(obj_groups)

        name_map = {}
        for vb in v["_base"].unique():
            parts = []
            for ob in obj_bases:
                if (
                    vb == ob
                    or (len(vb) > 3 and vb in ob)
                    or (len(ob) > 3 and ob in vb)
                ):
                    parts.append(obj_groups[ob])
            name_map[vb] = np.concatenate(parts) if parts else None

        o_lat = o["lat"].to_numpy()
        o_lon = o["lon"].to_numpy()

        matched_rows = []
        for vac in v.to_dict("records"):
            cand = name_map.get(vac["_base"])
            if cand is None:
                continue

            dist = self._haversine_km(
                vac["lat"], vac["lon"], o_lat[cand], o_lon[cand]
            )
            k = int(np.argmin(dist))
            best_distance = float(dist[k])
            if best_distance > self.max_distance_km:
                continue

            best = o.iloc[int(cand[k])]
            vacancy_city = vac.get("city")
            if pd.isna(vacancy_city) and vac.get("address"):
                vacancy_city = extract_city_from_address(vac.get("address"))

            matched_rows.append(
                {
                    "vacancy_id": vac.get("id"),
                    "vacancy_job": vac.get("job_name"),
                    "vacancy_employer": vac.get("employer_name"),
                    "vacancy_salary": vac.get("salary_min"),
                    "vacancy_city": vacancy_city,
                    "vacancy_category": vac.get("category", "Не указано"),
                    "object_name": best.get("name"),
                    "object_type": object_type,
                    "object_lat": float(best["lat"]),
                    "object_lon": float(best["lon"]),
                    "distance_km": round(best_distance, 3),
                }
            )

        result = pd.DataFrame(matched_rows)
        self.logger.info(f"Matched {len(result)} vacancies to {object_type}")
        return result

    def analyze(self, data: Dict[str, pd.DataFrame], **kwargs) -> pd.DataFrame:
        """Match vacancies to all infrastructure types."""
        vacancies = data.get("vacancies")
        if vacancies is None or vacancies.empty:
            self.logger.warning("No vacancies for matching")
            return pd.DataFrame()

        matched_list = []

        infrastructure_types = {
            "banks": "bank",
            "industries": "industry",
            "oil_gas": "oil_gas",
            "energy": "energy",
            "healthcare": "healthcare",
            "education": "education",
            "companies": "company",
            "beauty": "beauty",
            "retail": "retail",
        }

        distance_overrides = kwargs.get(
            "distance_overrides",
            {
                "industry": 0.5,
                "oil_gas": 5.0,
                "energy": 2.0,
                "company": 1.0,
                "healthcare": 0.3,
                "education": 0.3,
            },
        )

        for data_key, object_type in infrastructure_types.items():
            objects_df = data.get(data_key)
            if objects_df is None or objects_df.empty:
                continue

            objects_copy = objects_df.copy()
            if "lat" in objects_copy.columns:
                objects_copy["lat"] = objects_copy["lat"].apply(to_float)
            if "lon" in objects_copy.columns:
                objects_copy["lon"] = objects_copy["lon"].apply(to_float)

            old_distance = self.max_distance_km
            if object_type in distance_overrides:
                self.max_distance_km = distance_overrides[object_type]
                self.logger.debug(
                    f"Using custom distance {self.max_distance_km}km for {object_type}"
                )

            matched = self._match_vacancies_to_objects(
                vacancies, objects_copy, object_type
            )
            if not matched.empty:
                matched_list.append(matched)

            self.max_distance_km = old_distance

        if not matched_list:
            self.logger.warning("No matches found")
            return pd.DataFrame()

        result = pd.concat(matched_list, ignore_index=True)
        total_before = len(result)

        result["_prio"] = result["object_type"].map(self.TYPE_PRIORITY).fillna(99)
        result = result.sort_values(["_prio", "distance_km"])

        has_id = result["vacancy_id"].notna()
        result = pd.concat(
            [
                result[has_id].drop_duplicates(subset="vacancy_id", keep="first"),
                result[~has_id],
            ]
        )
        result = result.drop(columns="_prio").reset_index(drop=True)

        self.logger.info(
            f"Total matched vacancies: {len(result)} "
            f"(removed {total_before - len(result)} duplicates across types)"
        )
        return result