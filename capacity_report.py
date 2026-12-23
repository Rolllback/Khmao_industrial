import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import set_region
from parsers.osm_parser import OSMParser, CATEGORIES, CACHE_DIR
import analyzers.capacity_analyzer as ca
from analyzers.capacity_analyzer import CapacityAnalyzer

ROSSTAT_EMPLOYED = None  # например 120000; None - калибровка пропускается
COVERAGE = 0.6           # условная полнота OSM для непривязанного слоя

ca.NAME_RULES[:] = [
    ("processing",   r"цпс|упн|днс|укпг|упсв|подготовк|пункт сбора|дожимн|компрессорн"),
    ("pump_station", r"лпдс|нпс|нефтеперекачив|насосн|парк"),
    ("plant",        r"завод|гпз|нпз|переработ"),
    ("base",         r"баз[аы]|перевалк|склад"),
    ("field",        r"месторожд"),
]

PARENTS = [
    (r"газпромнефть|газпром нефть", "Газпром нефть"),
    (r"сургутнефтегаз",             "Сургутнефтегаз"),
    (r"транснефть",                 "Транснефть"),
    (r"газпром",                    "Газпром (прочие)"),
    (r"роснефть",                   "Роснефть"),
    (r"лукойл",                     "ЛУКОЙЛ"),
    (r"славнефть",                  "Славнефть"),
    (r"югранефтепром",              "НК Югранефтепром"),
]

NEEDED_COLS = {
    "geometry", "name", "operator", "owner",
    "industrial", "man_made", "landuse", "power",
    "element", "element_type", "id", "osmid",
}

BLUE, GREY = "#2F5D8C", "#B8C0CC"
NO_COMPANY = "не определено"

region = sys.argv[1] if len(sys.argv) > 1 else "khmao"
set_region(region)

PROCESSED = Path("data/processed")
CHARTS = Path("data/charts")
PROCESSED.mkdir(parents=True, exist_ok=True)
CHARTS.mkdir(parents=True, exist_ok=True)
CSV = dict(index=False, encoding="utf-8-sig")


def norm(x: str) -> str:
    x = str(x).lower()
    x = re.sub(r"[«»\"'“”]", "", x)
    x = re.sub(r"\b(ооо|оао|пао|ао|зао|нк|тпп|филиал)\b", "", x)
    return re.sub(r"\s+", " ", x).strip()


def parent(x) -> str | None:
    if pd.isna(x):
        return None
    n = norm(x)
    for pat, p in PARENTS:
        if re.search(pat, n):
            return p
    return None


def fmt(v: float) -> str:
    return f" {v:,.0f}".replace(",", " ")


def clean(ax) -> None:
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


osm = OSMParser(region=region)
data = {}
for name in ("oil_gas", "energy", "industries"):
    path = CACHE_DIR / f"{region}_{region}_{name}.csv"
    if path.exists():
        data[name] = pd.read_csv(path, usecols=lambda c: c in NEEDED_COLS, dtype=str)
    else:
        tag_groups, _ = CATEGORIES[name]
        df = osm._build_category(name, tag_groups, False, None)
        if df is not None:
            osm._save_intermediate(df, f"{region}_{name}.csv")
            data[name] = df

capacity = CapacityAnalyzer(region=region)
demand = capacity.analyze(data)
if demand.empty:
    raise SystemExit("Demand is empty: check OSM data")

demand.to_csv(PROCESSED / f"{region}_capacity_demand.csv", **CSV)
capacity.by_company(demand, sector="oil_gas").to_csv(
    PROCESSED / f"{region}_capacity_by_company.csv", **CSV)
summary = capacity.summary(demand)
summary.to_csv(PROCESSED / f"{region}_capacity_summary.csv", **CSV)
print("\n=== Сводка по категориям ===")
print(summary.to_string(index=False))

og = demand[demand["sector"] == "oil_gas"].copy()
og["has_company"] = og["company"] != NO_COMPANY
base = og["demand"].sum()
known = og[og["has_company"]]
floor = known["demand"].sum()
unattr = base - floor
share_known = floor / base if base else 0

scen = pd.DataFrame({
    "сценарий": ["Подтверждённый минимум", "Базовый (OSM как есть)",
                 f"С поправкой на неполноту (охват {COVERAGE:.0%})"],
    "с компанией": [floor, floor, floor],
    "без компании": [0, unattr, unattr / COVERAGE],
})
scen["всего"] = scen["с компанией"] + scen["без компании"]
scen.round(0).to_csv(PROCESSED / f"{region}_capacity_scenarios.csv", **CSV)
print("\n=== Сценарии, нефтегаз ===")
print(scen.round(0).to_string(index=False))

layers = (og.pivot_table(index="category", columns="has_company", values="demand",
                         aggfunc="sum", fill_value=0)
          .reindex(columns=[True, False], fill_value=0))
layers.columns = ["с компанией", "без компании"]
layers["всего"] = layers.sum(axis=1)
layers["доля без компании"] = (layers["без компании"] / layers["всего"]).round(3)
layers = layers.sort_values("всего", ascending=False)
layers.round(1).reset_index().to_csv(PROCESSED / f"{region}_capacity_layers.csv", **CSV)
print("\n=== Слои по категориям ===")
print(layers.round(1).to_string())

print(f"\nДоля спроса с известной компанией: {share_known:.1%}")
print("\n=== Топ-10 компаний (по тегам OSM) ===")
print(known.groupby("company")["demand"].sum().sort_values(ascending=False).head(10).round(1))

fig, ax = plt.subplots(figsize=(9, 4.5))
y = list(range(len(scen)))
ax.barh(y, scen["с компанией"], color=BLUE, label="с компанией (по тегам OSM)")
ax.barh(y, scen["без компании"], left=scen["с компанией"], color=GREY,
        label="без компании (модельная оценка)")
for i, t in enumerate(scen["всего"]):
    ax.text(t, i, fmt(t), va="center")
ax.set_yticks(y)
ax.set_yticklabels(scen["сценарий"])
ax.invert_yaxis()
ax.set_xlim(0, scen["всего"].max() * 1.15)
ax.set_xlabel("Спрос, рабочих мест")
ax.set_title("ХМАО: сценарии ёмкости спроса нефтегаза")
ax.legend(frameon=False, loc="lower right")
clean(ax)
plt.tight_layout()
plt.savefig(CHARTS / f"{region}_capacity_scenarios.png", dpi=200)
plt.close()

cat = layers.sort_values("всего")
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(cat.index, cat["с компанией"], color=BLUE, label="с компанией")
ax.barh(cat.index, cat["без компании"], left=cat["с компанией"], color=GREY,
        label="без компании")
for i, t in enumerate(cat["всего"]):
    ax.text(t, i, fmt(t), va="center")
ax.set_xlim(0, cat["всего"].max() * 1.15)
ax.set_xlabel("Спрос, рабочих мест (базовый сценарий)")
ax.set_title("ХМАО: нефтегаз, спрос по категориям объектов")
ax.legend(frameon=False, loc="lower right")
clean(ax)
plt.tight_layout()
plt.savefig(CHARTS / f"{region}_capacity_by_category.png", dpi=200)
plt.close()

vac_path = PROCESSED / f"{region}_vacancies.csv"
if vac_path.exists() and not known.empty:
    header = pd.read_csv(vac_path, nrows=0, encoding="utf-8-sig").columns
    emp_col = next((c for c in ("employer", "company", "company_name",
                                "employer_name", "работодатель") if c in header), None)
    if emp_col:
        v = pd.read_csv(vac_path, usecols=[emp_col], dtype=str, encoding="utf-8-sig")
        dem_p = (known.assign(group=known["company"].map(parent))
                 .dropna(subset=["group"]).groupby("group")["demand"].sum())
        vac_p = v[emp_col].map(parent).dropna().value_counts()
        cmp_df = (pd.concat([dem_p.rename("demand_osm"), vac_p.rename("vacancies")], axis=1)
                  .fillna(0).rename_axis("group").reset_index())
        cmp_df["vacancies_per_100_osm_jobs"] = (
            cmp_df["vacancies"] / cmp_df["demand_osm"].where(cmp_df["demand_osm"] > 0) * 100
        ).round(1)
        cmp_df = cmp_df.sort_values("vacancies", ascending=False)
        cmp_df.to_csv(PROCESSED / f"{region}_capacity_vs_vacancies.csv", **CSV)
        print("\n=== Спрос OSM и вакансии по группам компаний ===")
        print(cmp_df.to_string(index=False))
    else:
        print(f"\nКолонка работодателя не найдена. Колонки: {list(header)}")

if ROSSTAT_EMPLOYED:
    lam = ROSSTAT_EMPLOYED / base
    implied_cov = unattr / (ROSSTAT_EMPLOYED - floor) if ROSSTAT_EMPLOYED > floor else float("nan")
    print(f"\nКалибровочный коэффициент lambda = {lam:.2f}")
    print(f"Откалиброванный спрос нефтегаза: {base * lam:,.0f}")
    print(f"Охват OSM (COVERAGE), при котором сценарий совпадёт с Росстатом: {implied_cov:.2f}")
else:
    print("\nROSSTAT_EMPLOYED не задан: калибровка пропущена")