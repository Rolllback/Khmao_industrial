import pandas as pd
v = pd.read_csv("data/processed/khmao_vacancies.csv", encoding="utf-8-sig",
                usecols=lambda c: c in {"employer_name","city","salary_min","category","job_name"},
                dtype={"salary_min": "float64"}, low_memory=False)
print("Всего вакансий:", len(v))
s = v["salary_min"].where(v["salary_min"] > 0).dropna()
print("С зарплатой:", len(s), f"({len(s)/len(v):.1%})", "| медиана:", s.median(), "| средняя:", round(s.mean()))
print(v["city"].value_counts().head(5))
print(v["employer_name"].value_counts().head(10))
print(v["category"].value_counts(normalize=True).head(5).round(3))