"""Matplotlib-based chart generator (redesigned)."""

import re
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

from config import CHARTS_DIR, get_region_config
from core.visualizer import BaseVisualizer

try:
    from visualizers.chart_style import (
        ACCENT, ACCENT_SOFT, GRID, INK, MUTED, WARM, apply_style, draw_hbar,
        fmt_int, fmt_k, plot_donut, plot_hbar, plot_heatmap, plot_range,
        plot_stacked_share, save_fig, set_titles, short, style_axes,
    )
except ImportError:  # chart_style lies next to this file
    from .chart_style import (
        ACCENT, ACCENT_SOFT, GRID, INK, MUTED, WARM, apply_style, draw_hbar,
        fmt_int, fmt_k, plot_donut, plot_hbar, plot_heatmap, plot_range,
        plot_stacked_share, save_fig, set_titles, short, style_axes,
    )

format_large_number = fmt_k  # backward-compatible alias

SALARY_COL = "salary_min"
SALARY_NOTE = "нижняя граница вилки"

TYPE_RU = {
    "bank": "Банки", "industry": "Производства", "beauty": "Салоны красоты",
    "retail": "Магазины", "healthcare": "Здравоохранение",
    "education": "Образование", "company": "Компании",
    "oil_gas": "Нефтегаз", "energy": "Энергетика",
}

EDU_MAPPING = {
    "Не указано": "Не указано",
    "Tребования не предъявляются": "Без требований",
    "Высшее образование — бакалавриат": "Высшее",
    "Высшее образование — специалитет, магистратура": "Высшее",
    "Среднее профессиональное образование": "Среднее профессиональное",
    "Общее образование": "Общее",
}

JOB_GROUPS = [
    (r"администратор магазин|директор магазин|заведующ.* магазин", "Администратор магазина"),
    (r"операционист|кредитн|банковск|страхов", "Банки и страхование"),
    (r"программист|разработчик|системный администратор|администратор баз|тестировщик|информационн.* систем|информационн.* технолог", "ИТ-специалисты"),
    (r"парикмахер|маникюр|косметолог|визажист|барбер|бровист|ногт", "Мастера красоты"),
    (r"продав|кассир", "Продавец, кассир"),
    (r"водител", "Водитель"),
    (r"автомеханик|автослесар|шиномонтаж|автоэлектрик|ремонту автомобил|автомойщик|мойщик автомобил", "Автосервис"),
    (r"официант|бармен|бариста|мойщик посуд|буфетчик|раздатчик", "Официант, бармен, мойщик посуды"),
    (r"повар|пекарь|кондитер|кухонн", "Повар, пекарь, кондитер"),
    (r"уборщ|дворник|клинер|благоустройств", "Уборщик, дворник, благоустройство"),
    (r"фармацевт|провизор", "Фармацевт"),
    (r"медицинск|медсестр|медбрат|фельдшер|санитар|врач|акушер|лаборант|стоматолог|хирург|терапевт|педиатр|анестезиолог|рентген|психиатр|невролог", "Медицинский персонал"),
    (r"няня|нянечка|сиделка|социальн", "Социальные работники, уход"),
    (r"учитель|воспитател|преподавател|педагог|логопед|психолог|методист|вожат|тьютор|музыкальный руководитель", "Педагог"),
    (r"тренер|инструктор по физическ|инструктор-методист", "Тренер, инструктор"),
    (r"электромонт[её]р|электрик", "Электромонтёр, электрик"),
    (r"сварщик|электрогазосвар", "Сварщик"),
    (r"сантехник", "Сантехник"),
    (r"котельн|кочегар", "Котельные"),
    (r"нефт|скважин|бурил|бурени|буров|добыч|геолог|геофиз", "Нефтегаз (бурение, добыча, геология)"),
    (r"слесар", "Слесарь"),
    (r"токар|фрезеров|станочник|оператор станк", "Станочники"),
    (r"машинист|тракторист|экскаватор|бульдозер|автогрейдер", "Машинист, тракторист (спецтехника)"),
    (r"грузчик|стропальщик|сборщик заказ|кладовщик|комплектовщик", "Склад и погрузка"),
    (r"плотник|каменщик|штукатур|маляр|монтажник|бетонщик|арматурщик|кровельщик", "Строительные рабочие"),
    (r"швея|портн|закройщик|пошив", "Швея, портной"),
    (r"подсобн|разнорабоч", "Подсобный рабочий"),
    (r"комплексному обслуживанию", "Рабочий по обслуживанию зданий"),
    (r"охране труда", "Специалист по охране труда"),
    (r"охранник|сторож|вахт[её]р", "Охранник, сторож"),
    (r"лесник|лесничий|лесн.* пожарн|парашютист|десантник", "Лесная охрана"),
    (r"пожарн|спасател|полицейск|военн|следовател|участков", "МЧС, полиция, силовые"),
    (r"матрос|судоводитель|капитан|рулевой|моторист|боцман", "Речной флот"),
    (r"пилот|бортмеханик|бортпроводник|авиац|авиатехник", "Авиация"),
    (r"почтальон|почтов", "Почтовая связь"),
    (r"курьер", "Курьер"),
    (r"бухгалтер|экономист", "Бухгалтер, экономист"),
    (r"юрисконсульт|юрист", "Юрист"),
    (r"делопроизводитель|секретарь|офис-менеджер|помощник руководителя|по кадрам|архивариус", "Офис, кадры, делопроизводство"),
    (r"логист|снабжен|закупк|экспедитор|диспетчер", "Логистика, снабжение, диспетчеры"),
    (r"маркетолог|рекламн|копирайтер|дизайнер", "Маркетинг, дизайн"),
    (r"риэлтор|по недвижимости", "Недвижимость"),
    (r"ветеринар|агроном|зоотехник|животновод|доярк|скотник", "Сельское хозяйство, ветеринария"),
    (r"менеджер", "Менеджер"),
    (r"инженер", "Инженер"),
    (r"^мастер( |$)", "Мастер (участка, смены)"),
    (r"директор|руководител|начальник|заместитель|управляющ|заведующ", "Руководители"),
]
_JOB_GROUPS_COMPILED = [(re.compile(p), label) for p, label in JOB_GROUPS]


def group_job_name(name) -> Optional[str]:
    """Map a raw vacancy title to a broader profession group."""
    if name is None or pd.isna(name):
        return None
    text = re.sub(r"\s+", " ", str(name)).strip().lower()
    for pattern, label in _JOB_GROUPS_COMPILED:
        if pattern.search(text):
            return label
    return text.capitalize()


class ChartVisualizer(BaseVisualizer):
    """Generate charts with one consistent, minimal style."""

    def __init__(self, region: str = None):
        super().__init__("charts", region)
        self.region_config = get_region_config(region) if region else None
        self.region_name = (
            self.region_config["name"] if self.region_config else "Регион"
        )
        apply_style()

    # ------------------------------------------------------------------ utils
    def _get_chart_path(self, filename: str) -> str:
        if self.region:
            filename = f"{self.region}_{filename}"
        return str(CHARTS_DIR / filename)

    def _sub(self, n: int, extra: str = "") -> str:
        text = f"{self.region_name}  ·  {fmt_int(n)} вакансий"
        return f"{text}  ·  {extra}" if extra else text

    def _run(self, func, *args, **kwargs) -> Optional[str]:
        try:
            return func(*args, **kwargs)
        except Exception as e:  # one broken chart must not stop the others
            self.logger.warning(f"{func.__name__} failed: {e}")
            plt.close("all")
            return None

    @staticmethod
    def _read_csv(path: str) -> pd.DataFrame:
        p = Path(path)
        return pd.read_csv(p, encoding="utf-8-sig") if p.exists() else pd.DataFrame()

    # ------------------------------------------------------------- dispatcher
    def visualize(
        self,
        data: pd.DataFrame,
        matched_df: pd.DataFrame = None,
        objects_agg_df: pd.DataFrame = None,
        **kwargs,
    ) -> List[str]:
        if data.empty:
            self.logger.warning("No data for charts")
            return []

        v = data.copy()
        if SALARY_COL in v.columns:
            v[SALARY_COL] = pd.to_numeric(v[SALARY_COL], errors="coerce")
        if "job_name" in v.columns:
            v["job_group"] = v["job_name"].map(group_job_name)

        has = lambda *cols: all(c in v.columns for c in cols)
        has_matched = matched_df is not None and not matched_df.empty
        has_objects = objects_agg_df is not None and not objects_agg_df.empty

        plan = [
            (has("category"), self._plot_category_donut, (v,)),
            (has("category", SALARY_COL), self._plot_salary_by_category, (v,)),
            (has("job_group"), self._plot_top_jobs, (v,)),
            (has("employer_name"), self._plot_top_employers, (v,)),
            (True, self._plot_banks_distribution, ()),
            (True, self._plot_infrastructure_summary, ()),
            (has(SALARY_COL), self._plot_salary_histogram, (v,)),
            (has("city"), self._plot_vacancies_by_city, (v,)),
            (has("city", SALARY_COL), self._plot_salary_by_city, (v,)),
            (has_matched and "vacancy_category" in matched_df.columns,
             self._plot_category_by_object_type, (matched_df,)),
            (has_objects and "vacancies_count" in objects_agg_df.columns,
             self._plot_top_objects_by_vacancies, (objects_agg_df,)),
            (has_objects and "avg_salary" in objects_agg_df.columns,
             self._plot_top_objects_by_salary, (objects_agg_df,)),
            (has("experience"), self._plot_experience_donut, (v,)),
            (has("education"), self._plot_education_donut, (v,)),
            (has("category", SALARY_COL), self._plot_salary_boxplot_by_category, (v,)),
            (has_matched and "object_type" in matched_df.columns,
             self._plot_matched_vacancies_by_object_type, (matched_df,)),
            # new charts
            (has("job_group", SALARY_COL), self._plot_salary_by_job_group, (v,)),
            (has("employer_name", "job_group"), self._plot_employer_job_mix, (v,)),
            (has("employer_name", "category"), self._plot_employer_category_mix, (v,)),
            (has("employer_name"), self._plot_employer_concentration, (v,)),
            (has("employer_name", SALARY_COL), self._plot_employer_bubble, (v,)),
            (has("experience", SALARY_COL), self._plot_salary_by_experience, (v,)),
            (has("job_group", SALARY_COL), self._plot_salary_transparency, (v,)),
            (has("city", "job_group"), self._plot_city_group_share, (v,)),
            (has("city", "job_group", SALARY_COL), self._plot_city_group_salary, (v,)),
            (has("source_date"), self._plot_weekly_dynamics, (v,)),
        ]

        saved = []
        for enabled, func, args in plan:
            if not enabled:
                continue
            path = self._run(func, *args)
            if path:
                saved.append(path)

        self.logger.info(
            f"Generated {len(saved)} charts for region {self.region_name}"
        )
        return saved

    # ------------------------------------------------------- generic builders
    def _salary_range_chart(self, vacancies, group_col, title, filename,
                            min_n=15, top_n=20) -> Optional[str]:
        df = vacancies[(vacancies[SALARY_COL] > 0) & vacancies[group_col].notna()]
        if df.empty:
            return None
        g = df.groupby(group_col)[SALARY_COL]
        st = pd.DataFrame({
            "n": g.size(), "med": g.median(),
            "q25": g.quantile(0.25), "q75": g.quantile(0.75),
        })
        st = st[st["n"] >= min_n].sort_values("med", ascending=False).head(top_n)
        if st.empty:
            return None
        sub = self._sub(
            int(st["n"].sum()),
            f"точка — медиана, полоса — 25–75-й процентиль; группы от {min_n} вакансий с зарплатой",
        )
        fig, _ = plot_range(st, title, sub, f"Зарплата, руб. ({SALARY_NOTE})")
        return save_fig(fig, self._get_chart_path(filename))

    def _mix_chart(self, vacancies, col, title, filename, top_n=15,
                   n_groups=8) -> Optional[str]:
        df = vacancies.dropna(subset=["employer_name", col])
        if df.empty:
            return None
        top_emp = df["employer_name"].value_counts().head(top_n)
        sub = df[df["employer_name"].isin(top_emp.index)].copy()
        top_groups = sub[col].value_counts().head(n_groups).index
        sub["_seg"] = np.where(sub[col].isin(top_groups), sub[col], "Другие")
        ct = pd.crosstab(sub["employer_name"], sub["_seg"], normalize="index") * 100
        cols = [g for g in top_groups if g in ct.columns]
        if "Другие" in ct.columns:
            cols.append("Другие")
        ct = ct.loc[top_emp.index, cols]
        sub_text = self._sub(len(sub), f"топ-{len(top_emp)} работодателей по числу вакансий")
        fig, _ = plot_stacked_share(ct, top_emp, title, sub_text)
        return save_fig(fig, self._get_chart_path(filename))

    # ------------------------------------------------------- original charts
    def _plot_category_donut(self, vacancies) -> Optional[str]:
        counts = vacancies["category"].value_counts()
        if counts.empty:
            return None
        fig, _ = plot_donut(
            counts, "Вакансии по категориям профессий",
            self._sub(int(counts.sum())), min_share=0.02,
        )
        return save_fig(fig, self._get_chart_path("01_category_distribution_pie.png"))

    def _plot_salary_by_category(self, vacancies) -> Optional[str]:
        return self._salary_range_chart(
            vacancies, "category", "Зарплата по категориям профессий",
            "02_salary_by_category_barh.png",
        )

    def _plot_top_jobs(self, vacancies, top_n: int = 15) -> Optional[str]:
        counts = vacancies["job_group"].dropna().value_counts()
        if counts.empty:
            return None
        total = counts.sum()
        top = counts.head(top_n)
        notes = [f"{v / total:.1%}" for v in top.values]
        fig, _ = plot_hbar(
            top.index, top.values, f"Топ-{top_n} групп профессий",
            self._sub(int(total), "подпись — доля от всех вакансий"),
            "Количество вакансий", annotations=notes, highlight=3,
        )
        return save_fig(fig, self._get_chart_path(f"03_top_{top_n}_jobs_barh.png"))

    def _plot_top_employers(self, vacancies, top_n: int = 15) -> Optional[str]:
        counts = vacancies["employer_name"].dropna().value_counts()
        if counts.empty:
            return None
        total = counts.sum()
        top = counts.head(top_n)
        notes = [f"{v / total:.1%}" for v in top.values]
        fig, _ = plot_hbar(
            top.index, top.values, f"Топ-{top_n} работодателей",
            self._sub(int(total), f"на топ-{top_n} приходится {top.sum() / total:.0%} вакансий"),
            "Количество вакансий", annotations=notes, highlight=3,
        )
        return save_fig(fig, self._get_chart_path(f"04_top_{top_n}_employers_barh.png"))

    def _plot_banks_distribution(self) -> Optional[str]:
        banks = self._read_csv(f"data/processed/{self.region}_banks_distribution.csv")
        atms = self._read_csv(f"data/processed/{self.region}_atms_distribution.csv")
        if banks.empty and atms.empty:
            return None
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        panels = [
            (axes[0], banks, "bank_name", "branches_count", "Отделения банков"),
            (axes[1], atms, "brand_name", "atms_count", "Банкоматы"),
        ]
        for ax, df, name_col, val_col, ttl in panels:
            if df.empty:
                ax.set_visible(False)
                continue
            top = df.head(10)
            draw_hbar(ax, top[name_col].values, top[val_col].values, highlight=3,
                      label_width=30)
            ax.set_title(ttl, loc="left", fontsize=13, fontweight="bold", pad=10)
        fig.suptitle(f"Банки и банкоматы — топ-10\n{self.region_name}", x=0.01,
                     ha="left", fontsize=15, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        return save_fig(fig, self._get_chart_path("05_banks_distribution.png"))

    def _plot_infrastructure_summary(self) -> Optional[str]:
        r = self.region
        banks = self._read_csv(f"data/raw/{r}_banks.csv")
        parts = {}
        if not banks.empty:
            if "amenity" in banks.columns:
                parts["Банки"] = int((banks["amenity"] == "bank").sum())
                parts["Банкоматы"] = int((banks["amenity"] == "atm").sum())
            else:
                parts["Банки"] = len(banks)
        for label, fname in [("Производства", "industries"),
                             ("Салоны красоты", "beauty"), ("Магазины", "retail")]:
            df = self._read_csv(f"data/raw/{r}_{fname}.csv")
            if not df.empty:
                parts[label] = len(df)
        if not parts:
            return None
        s = pd.Series(parts).sort_values(ascending=False)
        fig, _ = plot_hbar(
            s.index, s.values, "Объекты инфраструктуры (OSM)",
            self._sub(0).replace("0 вакансий", "объекты из OpenStreetMap"),
            "Количество объектов", highlight=0,
        )
        return save_fig(fig, self._get_chart_path("06_infrastructure_summary_bar.png"))

    def _plot_salary_histogram(self, vacancies) -> Optional[str]:
        sal = vacancies.loc[vacancies[SALARY_COL] > 0, SALARY_COL].dropna()
        if sal.empty:
            return None
        cap = sal.quantile(0.99)
        shown = sal[sal <= cap]
        q25, med, q75 = sal.quantile([0.25, 0.5, 0.75])
        fig, ax = plt.subplots(figsize=(11.5, 6.2))
        ax.hist(shown, bins=30, color=ACCENT_SOFT, edgecolor="white")
        ax.axvspan(q25, q75, color=ACCENT, alpha=0.08, label="25–75-й процентиль")
        ax.axvline(med, color=ACCENT, linewidth=2.2,
                   label=f"Медиана: {fmt_int(med)} руб.")
        ax.axvline(sal.mean(), color=WARM, linewidth=1.8, linestyle="--",
                   label=f"Среднее: {fmt_int(sal.mean())} руб.")
        ax.set_xlabel(f"Зарплата, руб. ({SALARY_NOTE})", color=MUTED)
        ax.set_ylabel("Количество вакансий", color=MUTED)
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_k))
        ax.legend(frameon=False, loc="upper right")
        style_axes(ax, "y")
        set_titles(ax, "Распределение зарплат",
                   self._sub(len(sal), f"показаны значения до 99-го процентиля ({fmt_int(cap)} руб.)"))
        return save_fig(fig, self._get_chart_path("07_salary_histogram.png"))

    def _plot_vacancies_by_city(self, vacancies, top_n: int = 15) -> Optional[str]:
        counts = vacancies["city"].dropna().value_counts()
        if counts.empty:
            return None
        total = counts.sum()
        top = counts.head(top_n)
        notes = [f"{v / total:.1%}" for v in top.values]
        fig, _ = plot_hbar(
            top.index, top.values, "Вакансии по городам",
            self._sub(int(total), f"показаны топ-{len(top)} городов"),
            "Количество вакансий", annotations=notes, highlight=3,
        )
        return save_fig(fig, self._get_chart_path("08_vacancies_by_city.png"))

    def _plot_salary_by_city(self, vacancies, min_n: int = 10) -> Optional[str]:
        return self._salary_range_chart(
            vacancies, "city", "Зарплата по городам", "09_salary_by_city_barh.png",
            min_n=min_n, top_n=25,
        )

    def _plot_category_by_object_type(self, matched_df) -> Optional[str]:
        m = matched_df.copy()
        m["vacancy_category"] = m["vacancy_category"].fillna("Не указано")
        m["object_type"] = m["object_type"].map(lambda t: TYPE_RU.get(t, t))
        top_cats = m["vacancy_category"].value_counts().head(8).index
        m["_seg"] = np.where(m["vacancy_category"].isin(top_cats),
                             m["vacancy_category"], "Другие")
        ct = pd.crosstab(m["object_type"], m["_seg"], normalize="index") * 100
        cols = [c for c in top_cats if c in ct.columns]
        if "Другие" in ct.columns:
            cols.append("Другие")
        counts = m["object_type"].value_counts()
        ct = ct.loc[counts.index, cols]
        fig, _ = plot_stacked_share(
            ct, counts, "Категории профессий по типам объектов",
            self._sub(len(m), "доли внутри каждого типа объекта"),
        )
        return save_fig(fig, self._get_chart_path("10_category_by_object_type.png"))

    def _plot_top_objects_by_vacancies(self, objects_agg_df, top_n: int = 20):
        top = objects_agg_df.nlargest(top_n, "vacancies_count")
        if top.empty:
            return None
        fig, _ = plot_hbar(
            top["object_name"].astype(str).values, top["vacancies_count"].values,
            f"Топ-{top_n} объектов по числу вакансий", self.region_name,
            "Количество вакансий", highlight=3, label_width=48,
        )
        return save_fig(fig, self._get_chart_path(f"11_top_{top_n}_objects_by_vacancies.png"))

    def _plot_top_objects_by_salary(self, objects_agg_df, top_n: int = 20):
        top = objects_agg_df[objects_agg_df["avg_salary"] > 0].nlargest(top_n, "avg_salary")
        if top.empty:
            return None
        fig, _ = plot_hbar(
            top["object_name"].astype(str).values, top["avg_salary"].values,
            f"Топ-{top_n} объектов по средней зарплате", self.region_name,
            "Средняя зарплата, руб.", highlight=3, label_width=48, axis_fmt=fmt_k,
        )
        return save_fig(fig, self._get_chart_path(f"12_top_{top_n}_objects_by_salary.png"))

    def _plot_experience_donut(self, vacancies) -> Optional[str]:
        exp = vacancies["experience"].dropna()
        if exp.empty:
            return None
        bins = [-0.01, 0.0, 1.0, 3.0, 5.0, np.inf]
        labels = ["Без опыта", "До 1 года", "1–3 года", "3–5 лет", "Более 5 лет"]
        grouped = pd.cut(exp, bins=bins, labels=labels).value_counts().reindex(labels)
        fig, _ = plot_donut(grouped.dropna(), "Требования к опыту работы",
                            self._sub(len(exp)), min_share=0.0)
        return save_fig(fig, self._get_chart_path("13_experience_distribution_pie.png"))

    def _plot_education_donut(self, vacancies) -> Optional[str]:
        edu = vacancies["education"].dropna().map(lambda x: EDU_MAPPING.get(x, x))
        counts = edu.value_counts()
        if counts.empty:
            return None
        fig, _ = plot_donut(counts, "Требования к образованию",
                            self._sub(int(counts.sum())), min_share=0.05,
                            other_label="Остальные")
        return save_fig(fig, self._get_chart_path("14_education_distribution_pie.png"))

    def _plot_salary_boxplot_by_category(self, vacancies, top_n: int = 15):
        df = vacancies[(vacancies[SALARY_COL] > 0) & vacancies["category"].notna()]
        if df.empty:
            return None
        top_cats = df["category"].value_counts().head(top_n).index
        df = df[df["category"].isin(top_cats)]
        order = df.groupby("category")[SALARY_COL].median().sort_values(ascending=False).index
        data = [df.loc[df["category"] == c, SALARY_COL].values for c in order]
        fig, ax = plt.subplots(figsize=(11.5, max(4.5, 0.5 * len(order) + 2.4)))
        bp = ax.boxplot(data, vert=False, patch_artist=True, showfliers=False,
                        widths=0.6, medianprops=dict(color=INK, linewidth=2))
        for patch in bp["boxes"]:
            patch.set(facecolor=ACCENT_SOFT, edgecolor=ACCENT)
        for w in bp["whiskers"] + bp["caps"]:
            w.set(color=ACCENT)
        ax.set_yticklabels([f"{short(c, 36)} (n={len(d)})" for c, d in zip(order, data)],
                           fontsize=10)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_k))
        ax.set_xlabel(f"Зарплата, руб. ({SALARY_NOTE})", color=MUTED)
        style_axes(ax, "x")
        set_titles(ax, "Разброс зарплат по категориям",
                   self._sub(len(df), "ящик — 25–75-й процентиль, линия — медиана, выбросы скрыты"))
        return save_fig(fig, self._get_chart_path("15_salary_boxplot_by_category.png"))

    def _plot_matched_vacancies_by_object_type(self, matched_df) -> Optional[str]:
        counts = matched_df["object_type"].map(lambda t: TYPE_RU.get(t, t)).value_counts()
        if counts.empty:
            return None
        fig, _ = plot_donut(counts, "Связанные вакансии по типам объектов",
                            self._sub(int(counts.sum())), min_share=0.02)
        return save_fig(fig, self._get_chart_path("16_matched_vacancies_by_object_type.png"))

    # ------------------------------------------------------------ new charts
    def _plot_salary_by_job_group(self, vacancies) -> Optional[str]:
        return self._salary_range_chart(
            vacancies, "job_group", "Зарплата по группам профессий",
            "17_salary_by_job_group.png", min_n=15, top_n=25,
        )

    def _plot_employer_job_mix(self, vacancies) -> Optional[str]:
        return self._mix_chart(
            vacancies, "job_group", "Какие профессии нанимают крупнейшие работодатели",
            "18_employer_job_mix.png",
        )

    def _plot_employer_category_mix(self, vacancies) -> Optional[str]:
        return self._mix_chart(
            vacancies, "category", "Категории вакансий у крупнейших работодателей",
            "19_employer_category_mix.png",
        )

    def _plot_employer_concentration(self, vacancies, max_rank: int = 100):
        counts = vacancies["employer_name"].dropna().value_counts()
        if len(counts) < 5:
            return None
        share = counts / counts.sum() * 100
        cum = share.cumsum()
        hhi = float((share ** 2).sum())
        k = min(max_rank, len(counts))
        x = np.arange(1, k + 1)
        fig, ax = plt.subplots(figsize=(11, 6.2))
        ax.fill_between(x, cum.values[:k], color=ACCENT_SOFT, alpha=0.5)
        ax.plot(x, cum.values[:k], color=ACCENT, linewidth=2.5)
        for r in (1, 5, 10, 20, 50):
            if r <= k:
                ax.scatter(r, cum.iloc[r - 1], color=ACCENT, zorder=3)
                ax.annotate(f"топ-{r}: {cum.iloc[r - 1]:.0f}%", (r, cum.iloc[r - 1]),
                            textcoords="offset points", xytext=(8, -16), fontsize=10)
        ax.set_ylim(0, 100)
        ax.set_xlim(0, k)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.set_xlabel("Работодатели, ранжированные по числу вакансий", color=MUTED)
        ax.set_ylabel("Накопленная доля вакансий", color=MUTED)
        style_axes(ax, "y")
        set_titles(ax, "Концентрация вакансий у работодателей",
                   self._sub(int(counts.sum()),
                             f"{len(counts)} работодателей · индекс Херфиндаля–Хиршмана {hhi:.0f}"))
        return save_fig(fig, self._get_chart_path("20_employer_concentration.png"))

    def _plot_employer_bubble(self, vacancies, top_n: int = 30, min_salary_n: int = 3):
        df = vacancies.dropna(subset=["employer_name"])
        cnt = df["employer_name"].value_counts().head(top_n)
        sal = (df[df[SALARY_COL] > 0].groupby("employer_name")[SALARY_COL]
               .agg(med="median", k="count"))
        st = cnt.to_frame("n").join(sal, how="left")
        st = st[st["k"] >= min_salary_n]
        if len(st) < 5:
            return None
        overall = float(df.loc[df[SALARY_COL] > 0, SALARY_COL].median())
        fig, ax = plt.subplots(figsize=(11.5, 7))
        ax.scatter(st["n"], st["med"], s=np.clip(st["k"] * 14, 40, 900),
                   color=ACCENT, alpha=0.55, edgecolor="white", linewidth=1)
        ax.axhline(overall, color=MUTED, linestyle="--", linewidth=1)
        ax.text(ax.get_xlim()[1], overall, f" медиана по всем: {fmt_int(overall)}",
                va="bottom", ha="right", fontsize=9, color=MUTED)
        for name, row in st.sort_values("n", ascending=False).head(10).iterrows():
            ax.annotate(short(name, 28), (row["n"], row["med"]),
                        textcoords="offset points", xytext=(7, 5), fontsize=9)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_k))
        ax.set_xlabel("Число вакансий (лог. шкала)", color=MUTED)
        ax.set_ylabel(f"Медианная зарплата, руб. ({SALARY_NOTE})", color=MUTED)
        style_axes(ax, "y")
        set_titles(ax, "Кто нанимает много и кто платит больше",
                   self._sub(int(st["n"].sum()),
                             f"топ-{top_n} работодателей; размер пузыря — число вакансий с зарплатой"))
        return save_fig(fig, self._get_chart_path("21_employer_size_vs_salary.png"))

    def _plot_salary_by_experience(self, vacancies) -> Optional[str]:
        df = vacancies[(vacancies[SALARY_COL] > 0) & vacancies["experience"].notna()].copy()
        if df.empty:
            return None
        bins = [-0.01, 0.0, 1.0, 3.0, 5.0, np.inf]
        labels = ["Без опыта", "До 1 года", "1–3 года", "3–5 лет", "Более 5 лет"]
        df["exp_bin"] = pd.cut(df["experience"], bins=bins, labels=labels)
        g = df.groupby("exp_bin", observed=True)[SALARY_COL]
        st = pd.DataFrame({"n": g.size(), "med": g.median(),
                           "q25": g.quantile(0.25), "q75": g.quantile(0.75)})
        st = st[st["n"] >= 5]
        if st.empty:
            return None
        sub = self._sub(int(st["n"].sum()), "точка — медиана, полоса — 25–75-й процентиль")
        fig, _ = plot_range(st, "Зарплата и требуемый опыт", sub,
                            f"Зарплата, руб. ({SALARY_NOTE})")
        return save_fig(fig, self._get_chart_path("22_salary_by_experience.png"))

    def _plot_salary_transparency(self, vacancies, min_n: int = 30, top_n: int = 20):
        df = vacancies[vacancies["job_group"].notna()].copy()
        df["has_salary"] = (df[SALARY_COL] > 0).astype(float)
        g = df.groupby("job_group")["has_salary"].agg(share="mean", n="size")
        g = g[g["n"] >= min_n].sort_values("n", ascending=False).head(top_n)
        if g.empty:
            return None
        g = g.sort_values("share", ascending=False)
        notes = [f"(n={int(n)})" for n in g["n"]]
        fig, _ = plot_hbar(
            g.index, g["share"].values * 100, "Доля вакансий с указанной зарплатой",
            self._sub(int(g["n"].sum()), f"группы от {min_n} вакансий"),
            "Доля вакансий, %", value_fmt=lambda v: f"{v:.0f}%", annotations=notes,
            highlight=0,
        )
        return save_fig(fig, self._get_chart_path("23_salary_transparency.png"))

    def _city_tables(self, vacancies, min_city_n: int = 30, top_groups: int = 12):
        df = vacancies.dropna(subset=["city", "job_group"])
        city_counts = df["city"].value_counts()
        cities = city_counts[city_counts >= min_city_n].index
        if len(cities) < 2:
            return None
        df = df[df["city"].isin(cities)]
        groups = df["job_group"].value_counts().head(top_groups).index
        return df, list(cities), list(groups)

    def _plot_city_group_share(self, vacancies) -> Optional[str]:
        res = self._city_tables(vacancies)
        if res is None:
            return None
        df, cities, groups = res
        share = pd.crosstab(df["job_group"], df["city"], normalize="columns") * 100
        share = share.reindex(index=groups, columns=cities).fillna(0)
        n_city = df["city"].value_counts()
        share.columns = [f"{c}\n(n={n_city[c]})" for c in cities]
        fig, _ = plot_heatmap(
            share, "Структура вакансий по городам",
            self._sub(len(df), "доля группы профессий в вакансиях города, %"),
            fmt="{:.0f}", cmap="Blues", cbar_label="% вакансий города",
        )
        return save_fig(fig, self._get_chart_path("24_city_group_share_heatmap.png"))

    def _plot_city_group_salary(self, vacancies, min_cell_n: int = 8):
        res = self._city_tables(vacancies)
        if res is None:
            return None
        df, cities, groups = res
        df = df[df[SALARY_COL] > 0]
        if df.empty:
            return None
        med = df.pivot_table(index="job_group", columns="city",
                             values=SALARY_COL, aggfunc="median")
        cnt = df.pivot_table(index="job_group", columns="city",
                             values=SALARY_COL, aggfunc="count")
        med = med.reindex(index=groups, columns=cities)
        cnt = cnt.reindex(index=groups, columns=cities)
        med = med.where(cnt >= min_cell_n) / 1000.0
        if med.notna().sum().sum() < 4:
            return None
        fig, _ = plot_heatmap(
            med, "Медианная зарплата: группа профессий × город",
            self._sub(len(df), f"тыс. руб.; «–» — меньше {min_cell_n} вакансий с зарплатой"),
            fmt="{:.0f}", cmap="YlGnBu", cbar_label="тыс. руб.",
        )
        return save_fig(fig, self._get_chart_path("25_city_group_salary_heatmap.png"))

    def _plot_weekly_dynamics(self, vacancies) -> Optional[str]:
        dates = pd.to_datetime(vacancies["source_date"], errors="coerce", utc=True)
        dates = dates.dropna().dt.tz_localize(None)
        if dates.nunique() < 5:
            return None
        weekly = dates.dt.to_period("W").dt.start_time.value_counts().sort_index()
        if len(weekly) < 3:
            return None
        fig, ax = plt.subplots(figsize=(11.5, 5.8))
        ax.fill_between(weekly.index, weekly.values, color=ACCENT_SOFT, alpha=0.6)
        ax.plot(weekly.index, weekly.values, color=ACCENT, linewidth=2.2)
        ax.set_ylabel("Вакансий за неделю", color=MUTED)
        style_axes(ax, "y")
        fig.autofmt_xdate()
        set_titles(ax, "Когда опубликованы действующие вакансии",
                   self._sub(len(dates), "по неделям публикации; снимок на дату выгрузки"))
        return save_fig(fig, self._get_chart_path("26_vacancies_by_publication_week.png"))
