"""Rebuild data/merged_url.csv from the two public URL datasets.

Inputs (download them first, see data/README.md):
  data/raw/dataset_B_05_2020.csv   Hannousse & Yahiouche (2021), 11,430 URLs
  data/raw/urlset.csv              PhishStorm, Marchal et al. (2014), ~96,000 URLs

Output:
  data/merged_url.csv              columns: url, label  (1 = phishing, 0 = legitimate)

Run from the repository root:
  python src/build_merged_dataset.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def main() -> None:
    hannousse = pd.read_csv(RAW / "dataset_B_05_2020.csv", usecols=["url", "status"])
    hannousse["label"] = (hannousse["status"] == "phishing").astype(float)
    hannousse = hannousse[["url", "label"]]

    phishstorm = pd.read_csv(
        RAW / "urlset.csv", encoding="latin-1", on_bad_lines="skip", low_memory=False
    )
    phishstorm = phishstorm.rename(columns={"domain": "url"})[["url", "label"]]
    phishstorm["label"] = pd.to_numeric(phishstorm["label"], errors="coerce")

    merged = pd.concat([hannousse, phishstorm], ignore_index=True)
    out = ROOT / "data" / "merged_url.csv"
    merged.to_csv(out, index=False)
    print(f"wrote {out} with {len(merged):,} rows")
    print(merged["label"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
