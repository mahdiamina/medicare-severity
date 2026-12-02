import argparse
import re
from pathlib import Path

import requests

CATALOG = "https://data.cms.gov/data.json"
TITLE = "Medicare Inpatient Hospitals - by Provider and Service"
DATA_PAGE = "https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-provider-and-service"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the 2024 CMS inpatient CSV.")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    response = requests.get(CATALOG, timeout=120)
    response.raise_for_status()
    catalog = response.json()
    urls = []
    for dataset in catalog.get("dataset", []):
        if dataset.get("title", "").strip().lower() != TITLE.lower():
            continue
        for distribution in dataset.get("distribution", []):
            url = distribution.get("downloadURL", "")
            text = " ".join(str(distribution.get(key, "")) for key in ("title", "temporal", "description"))
            is_csv = distribution.get("mediaType") == "text/csv" or url.lower().endswith(".csv")
            if is_csv and url and re.search(rf"\b{args.year}\b", text + " " + url):
                urls.append(url)
    if not urls:
        raise SystemExit(f"CSV not found in the catalog. Download it manually from {DATA_PAGE}.")
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / f"inpatient_{args.year}.csv"
    temporary = destination.with_suffix(".part")
    with requests.get(urls[0], stream=True, timeout=120) as response:
        response.raise_for_status()
        with temporary.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)
    temporary.replace(destination)
    print(f"Saved {destination}")
