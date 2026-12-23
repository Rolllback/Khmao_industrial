import sys
import pandas as pd
from config import set_region
from parsers.osm_parser import OSMParser, CATEGORIES, CACHE_DIR
from analyzers.capacity_analyzer import CapacityAnalyzer

region = sys.argv[1] if len(sys.argv) > 1 else "khmao"
set_region(region)

osm = OSMParser(region=region)
data = {}
for name in ("oil_gas", "energy", "industries"):
    path = CACHE_DIR / f"{region}_{region}_{name}.csv"
    if path.exists():
        data[name] = pd.read_csv(path)
    else:
        tag_groups, _ = CATEGORIES[name]
        df = osm._build_category(name, tag_groups, False, None)
        if df is not None:
            osm._save_intermediate(df, f"{region}_{name}.csv")
            data[name] = df

capacity = CapacityAnalyzer(region=region)
demand = capacity.analyze(data)

out = "data/processed"
opts = dict(index=False, encoding="utf-8-sig")
demand.to_csv(f"{out}/{region}_capacity_demand.csv", **opts)
capacity.by_company(demand, sector="oil_gas").to_csv(f"{out}/{region}_capacity_by_company.csv", **opts)
summary = capacity.summary(demand)
summary.to_csv(f"{out}/{region}_capacity_summary.csv", **opts)
print(summary.to_string(index=False))