"""Text processing helper functions."""

import re
import pandas as pd
from typing import Optional


_LEGAL_FORMS = (
    r"пао|оао|зао|ао|ооо|ип|нко|ано|мбоу|мбдоу|мадоу|моу|гбоу|гбуз|огбуз|"
    r"бу|ау|мбу|мау|гбу|муп|гуп|пмуп|фгуп|фгбу|фгбоу|гау|мкоу|гкоу"
)
_LEGAL_RE = re.compile(rf"(?<![А-Яа-яЁёA-Za-z])({_LEGAL_FORMS})(?![А-Яа-яЁёA-Za-z])", re.IGNORECASE)


def extract_employer_base_name(employer_name: str) -> str:
    if not employer_name or pd.isna(employer_name):
        return ""
    name = str(employer_name)
    name = name.replace("«", " ").replace("»", " ").replace('"', " ").replace("'", " ")
    name = _LEGAL_RE.sub(" ", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip(" ,.-")

def extract_city_from_address(address: str) -> Optional[str]:
    if address is None or pd.isna(address):
        return None

    address_str = str(address)

    cities = [
        # ХМАО
        "Ханты-Мансийск", "Сургут", "Нижневартовск", "Нефтеюганск", "Когалым",
        "Урай", "Мегион", "Югорск", "Радужный", "Лангепас", "Пыть-Ях",
        "Нягань", "Покачи", "Белоярский", "Советский", "Югорск",
        # Белгородская область
        "Белгород", "Старый Оскол", "Губкин", "Шебекино", "Алексеевка",
        "Валуйки", "Новый Оскол", "Строитель", "Бирюч", "Грайворон",
        "Короча", "Ракитное", "Чернянка",
    ]
    cities = sorted(set(cities), key=len, reverse=True)

    # Совпадение со списком: только как отдельное слово
    for city in cities:
        pattern = r"(?<![А-Яа-яЁё-])" + re.escape(city) + r"(?![А-Яа-яЁё-])"
        if re.search(pattern, address_str, re.IGNORECASE):
            return city

    # Запасной шаблон: "г. Название", "пгт Название", "п. Название" и т.п.
    match = re.search(
        r"(?<![А-Яа-яЁё])(?:г|пгт|п|с|д)\.?\s+([А-ЯЁ][А-Яа-яЁё-]+(?:\s[А-ЯЁ][А-Яа-яЁё-]+)?)"
        r"(?=,|$|\s+(?:ул|улица|проспект|пр|пер|переулок|мкр))",
        address_str,
    )
    if match:
        city = match.group(1).strip()
        low = city.lower()
        if (
            2 < len(city) < 25
            and "округ" not in low
            and "област" not in low
            and "район" not in low
            and "югра" not in low
        ):
            return city

    return None


def match_names(name1: str, name2: str, threshold: float = 0.6) -> bool:
    """
    Check if two names match using partial containment.

    Args:
        name1: First name
        name2: Second name
        threshold: Not used (kept for API compatibility)

    Returns:
        True if names match
    """
    if pd.isna(name1) or pd.isna(name2):
        return False

    base1 = extract_employer_base_name(name1).lower()
    base2 = extract_employer_base_name(name2).lower()

    if not base1 or not base2:
        return False

    # Exact match
    if base1 == base2:
        return True

    # Partial match (longer contains shorter)
    if len(base1) > 3 and base1 in base2:
        return True
    if len(base2) > 3 and base2 in base1:
        return True

    return False
