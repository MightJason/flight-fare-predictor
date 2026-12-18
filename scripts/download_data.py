"""Download the DOT Consumer Airfare Report (Table 1a) from data.transportation.gov.

Source: https://data.transportation.gov/d/tfrh-tu9e  (public domain, U.S. Government)

Usage:
    python scripts/download_data.py               # 2010 onward -> data/airfares.csv
    python scripts/download_data.py --since 2000
"""

from __future__ import annotations

import argparse
import csv
import io
import urllib.parse
import urllib.request
from pathlib import Path

DATASET_URL = "https://data.transportation.gov/resource/tfrh-tu9e.csv"
COLUMNS = [
    "year", "quarter", "city1", "city2", "airport_1", "airport_2",
    "nsmiles", "passengers", "fare",
    "carrier_lg", "large_ms", "fare_lg",
    "carrier_low", "lf_ms", "fare_low",
]
PAGE_SIZE = 50_000


def fetch_page(since: int, offset: int) -> list[dict]:
    params = {
        "$select": ",".join(COLUMNS),
        "$where": f"year >= {since}",
        "$order": ":id",
        "$limit": PAGE_SIZE,
        "$offset": offset,
    }
    url = f"{DATASET_URL}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        text = resp.read().decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", type=int, default=2010, help="first year to include (default: 2010)")
    parser.add_argument("--out", type=Path, default=Path("data/airfares.csv"))
    args = parser.parse_args()

    rows: list[dict] = []
    while True:
        page = fetch_page(args.since, len(rows))
        rows.extend(page)
        print(f"  downloaded {len(rows):,} rows")
        if len(page) < PAGE_SIZE:
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows):,} rows to {args.out}")


if __name__ == "__main__":
    main()
