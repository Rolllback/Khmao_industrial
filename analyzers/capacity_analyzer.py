"""Labour demand capacity from OSM objects (oil & gas, energy, industry)."""

import re
from pathlib import Path
from typing import Dict, Optional

import geopandas as gpd
import pandas as pd
from shapely import wkt

from config import LOG_LEVEL
from utils.logger import setup_logger

SOURCE_CATEGORIES = ("oil_gas", "energy", "industries")
LICENSES_DIR = Path("data/raw")
AREA_CAP_M2 = 500_000  # потолок площади одного объекта для расчёта по площади

# basis: "area"  -> работников на 1000 м2 (с потолком AREA_CAP_M2)
#        "count" -> работников на один объект
#        "none"  -> спрос не считается (объект нужен только для привязки)
# ВСЕ КОЭФФИЦИЕНТЫ - ЗАГЛУШКИ: их нужно обосновать и заменить
COEFF = {
    "wellsite":        ("area",  {"engineer": 0.5, "worker": 0.5}),
    "well":            ("count", {"engineer": 0.2, "worker": 0.3}),
    "separator":       ("count", {"engineer": 1.0, "worker": 2.0}),
    "field":           ("none",  {}),
    "pump_station":    ("count", {"engineer": 5.0, "worker": 15.0}),
    "processing":      ("count", {"engineer": 8.0, "worker": 20.0}),
    "plant":           ("area",  {"engineer": 1.0, "worker": 3.0}),
    "base":            ("count", {"engineer": 5.0, "worker": 20.0}),
    "oil_site_other":  ("count", {"engineer": 2.0, "worker": 5.0}),
    "power":           ("area",  {"engineer": 1.0, "worker": 2.0}),
    "factory":         ("area",  {"engineer": 1.0, "worker": 4.0}),
    "industrial_zone": ("area",  {"engineer": 0.05, "worker": 0.15}),
}
PRIORITY = list(COEFF.keys())

SECTOR = {
    "wellsite": "oil_gas", "well": "oil_gas", "separator": "oil_gas",
    "field": "oil_gas", "pump_station": "oil_gas", "processing": "oil_gas",
    "plant": "oil_gas", "base": "oil_gas", "oil_site_other": "oil_gas",
    "power": "energy", "factory": "industry", "industrial_zone": "other",
}

NAME_RULES = [
    ("processing",   r"цпс|упн|днс|укпг|упсв|подготовк|пункт сбора|дожимн|компрессорн"),
    ("pump_station", r"лпдс|нпс|нефтеперекачив|насосн|парк"),
    ("plant",        r"завод|гпз|нпз|переработ"),
    ("base",         r"баз[аы]|перевалк|склад"),
    ("field",        r"месторожд"),
]

# ключ - фрагмент названия месторождения (нижний регистр) -> недропользователь
# ПРИМЕРЫ, ДОПОЛНИТЬ И ПРОВЕРИТЬ ПО ОФИЦИАЛЬНЫМ ДАННЫМ О ЛИЦЕНЗИЯХ
FIELD_COMPANY = {
    "самотлор": "Самотлорнефтегаз",
    "мамонтов": "РН-Юганскнефтегаз",
    "приобск": "Газпромнефть-Хантос",
}


def _val(row, key) -> str:
    v = row.get(key)
    return "" if v is None or pd.isna(v) else str(v)


def oil_subtype(name: str) -> str:
    n = (name or "").lower()
    for label, pat in NAME_RULES:
        if re.search(pat, n):
            return label
    return "oil_site_other"


def classify(row) -> Optional[str]:
    if _val(row, "industrial") == "wellsite":
        return "wellsite"
    if _val(row, "man_made") == "petroleum_well":
        return "well"
    if _val(row, "man_made") == "oil_gas_separator":
        return "separator"
    if _val(row, "industrial") in ("oil", "refinery", "natural_gas"):
        return oil_subtype(_val(row, "name"))
    if _val(row, "power") in ("plant", "generator"):
        return "power"
    if _val(row, "industrial") in ("factory", "manufacturing") or _val(row, "man_made") == "works":
        return "factory"
    if _val(row, "landuse") == "industrial":
        return "industrial_zone"
    return None


def _geom(g):
    return wkt.loads(g) if isinstance(g, str) else g


class CapacityAnalyzer:
    """Computes labour demand capacity per OSM object, category and company."""

    def __init__(self, region: str):
        self.region = region
        self.logger = setup_logger("capacity", LOG_LEVEL)

    def _collect(self, data: Dict[str, pd.DataFrame]) -> gpd.GeoDataFrame:
        parts = [pd.DataFrame(data[c]) for c in SOURCE_CATEGORIES
                 if c in data and data[c] is not None]
        if not parts:
            return gpd.GeoDataFrame()
        df = pd.concat(parts, ignore_index=True)
        df = df[df["geometry"].notna()].copy()

        for col in ("name", "operator", "owner"):
            if col not in df.columns:
                df[col] = pd.NA

        df["category"] = df.apply(classify, axis=1)
        df = df[df["category"].notna()].copy()

        type_col = next((c for c in ("element", "element_type") if c in df.columns), None)
        id_col = next((c for c in ("id", "osmid") if c in df.columns), None)
        if type_col and id_col:
            df["osm_key"] = df[type_col].astype(str) + "/" + df[id_col].astype(str)
        else:
            df["osm_key"] = df["geometry"].astype(str)

        df["_rank"] = df["category"].map({c: i for i, c in enumerate(PRIORITY)})
        before = len(df)
        df = df.sort_values("_rank").drop_duplicates("osm_key").drop(columns="_rank")
        self.logger.info(f"Objects: {before} -> {len(df)} after cross-category dedup")

        geoms = df["geometry"].apply(_geom)
        gdf = gpd.GeoDataFrame(df.drop(columns="geometry"), geometry=geoms.values,
                               crs="EPSG:4326").reset_index(drop=True)
        gdf["area_m2"] = gdf.to_crs("EPSG:6933").geometry.area.round(1)
        rep = gdf.geometry.representative_point()
        gdf["lon"], gdf["lat"] = rep.x, rep.y
        return gdf

    def _drop_wells_inside_wellsites(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        wells = gdf[gdf["category"] == "well"][["osm_key", "geometry"]]
        sites = gdf[gdf["category"] == "wellsite"][["geometry"]]
        if wells.empty or sites.empty:
            return gdf
        j = gpd.sjoin(wells, sites, how="inner", predicate="within")
        inside = set(j["osm_key"])
        self.logger.info(f"Wells inside wellsites (counted via site): {len(inside)}")
        return gdf[~gdf["osm_key"].isin(inside)].reset_index(drop=True)

    @staticmethod
    def _field_company(name: str) -> Optional[str]:
        n = (name or "").lower()
        for stem, company in FIELD_COMPANY.items():
            if stem in n:
                return company
        return None

    def _assign_company(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        gdf["company"] = gdf["operator"].fillna(gdf["owner"])
        gdf["company_source"] = "osm_tag"
        gdf.loc[gdf["company"].isna(), "company_source"] = "none"

        pts = gpd.GeoDataFrame(gdf[["osm_key"]], geometry=gdf.geometry.representative_point(),
                               crs="EPSG:4326")

        fields = gdf[gdf["category"] == "field"].copy()
        fields["field_company"] = fields["name"].apply(
            lambda x: self._field_company("" if pd.isna(x) else str(x)))
        fields = fields[fields["field_company"].notna()][["field_company", "geometry"]]
        if not fields.empty:
            j = gpd.sjoin(pts, fields, how="left", predicate="within")
            j = j[~j.index.duplicated()]
            miss = gdf["company"].isna() & j["field_company"].notna()
            gdf.loc[miss, "company"] = j.loc[miss, "field_company"]
            gdf.loc[miss, "company_source"] = "field_polygon"

        path = LICENSES_DIR / f"{self.region}_licenses.geojson"  # колонка company
        if path.exists():
            lic = gpd.read_file(path).to_crs("EPSG:4326")[["company", "geometry"]]
            lic = lic.rename(columns={"company": "lic_company"})
            j = gpd.sjoin(pts, lic, how="left", predicate="within")
            j = j[~j.index.duplicated()]
            miss = gdf["company"].isna() & j["lic_company"].notna()
            gdf.loc[miss, "company"] = j.loc[miss, "lic_company"]
            gdf.loc[miss, "company_source"] = "license_polygon"

        gdf["company"] = gdf["company"].fillna("не определено")
        return gdf

    def analyze(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        gdf = self._collect(data)
        if gdf.empty:
            return pd.DataFrame()
        gdf = self._drop_wells_inside_wellsites(gdf)
        gdf = self._assign_company(gdf)

        parts = []
        for cat, (basis, prof_coeff) in COEFF.items():
            if basis == "none":
                continue
            sub = gdf[gdf["category"] == cat]
            if sub.empty:
                continue
            if basis == "area":
                factor = sub["area_m2"].fillna(0).clip(upper=AREA_CAP_M2) / 1000
            else:
                factor = pd.Series(1.0, index=sub.index)
            for prof, a in prof_coeff.items():
                parts.append(pd.DataFrame({
                    "osm_key": sub["osm_key"], "category": cat, "sector": SECTOR[cat],
                    "company": sub["company"], "company_source": sub["company_source"],
                    "name": sub["name"], "lat": sub["lat"], "lon": sub["lon"],
                    "area_m2": sub["area_m2"], "profession": prof,
                    "demand": factor * a,
                }))
        demand = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        self.logger.info(
            f"Total demand capacity: {demand['demand'].sum():,.0f} jobs, "
            f"{demand['osm_key'].nunique()} objects")
        return demand

    @staticmethod
    def by_company(demand: pd.DataFrame, sector: Optional[str] = None) -> pd.DataFrame:
        d = demand if sector is None else demand[demand["sector"] == sector]
        return (d.pivot_table(index="company", columns="profession",
                              values="demand", aggfunc="sum", fill_value=0)
                .assign(total=lambda t: t.sum(axis=1))
                .sort_values("total", ascending=False)
                .reset_index())

    @staticmethod
    def summary(demand: pd.DataFrame) -> pd.DataFrame:
        s = (demand.groupby(["sector", "category"])
             .agg(objects=("osm_key", "nunique"), jobs=("demand", "sum"))
             .reset_index())
        undef = (demand[demand["company"] == "не определено"]
                 .groupby(["sector", "category"])["demand"].sum().rename("jobs_no_company"))
        s = s.merge(undef.reset_index(), on=["sector", "category"], how="left").fillna(0)
        s["share_no_company"] = (s["jobs_no_company"] / s["jobs"]).round(3)
        return s.sort_values("jobs", ascending=False)