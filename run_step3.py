import sys
from config import set_region
from parsers.trudvsem_parser import TrudvsemParser

region = sys.argv[1] if len(sys.argv) > 1 else "surgut"
set_region(region)

df = TrudvsemParser(region=region).parse()
print(f"Vacancies: {len(df)}")
print(df.head())