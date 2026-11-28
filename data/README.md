# Data

## Files in this folder

| File | Rows | Description |
|---|---:|---|
| `merged_url.csv` | 107,435 | `url`, `label` (1 = phishing, 0 = legitimate). The two source datasets concatenated. 92 rows have a missing label. |
| `final_data.csv` | 107,343 | The cleaned dataset (missing labels dropped) with the 35 extracted features. Columns: `url`, `label`, then the features. |

Notebooks 05–07 also write `feature_importance.csv`, `mutual_features.csv` and `RFECV_features.csv` here. These are generated files and are not tracked by git.

## Sources of the unified dataset

1. **PhishStorm URL dataset**: 96,018 URLs (48,009 legitimate, 48,009 phishing), file `urlset.csv`.
   S. Marchal, J. François, R. State, T. Engel. *PhishStorm: Detecting Phishing With Streaming Analytics.* IEEE Transactions on Network and Service Management, 11(4):458–471, 2014. [doi:10.1109/TNSM.2014.2377295](https://doi.org/10.1109/TNSM.2014.2377295).
   Download: [Aalto University research portal](https://research.aalto.fi/en/datasets/phishstorm-phishing-legitimate-url-dataset/). The licence is listed as unspecified.

2. **Web page phishing detection**: 11,430 URLs (balanced), file `dataset_B_05_2020.csv`.
   A. Hannousse, S. Yahiouche. Mendeley Data, 2021. [doi:10.17632/c2gw7fy2j4](https://data.mendeley.com/datasets/c2gw7fy2j4/3).

To rebuild `merged_url.csv`, put both files in `data/raw/` and run `python src/build_merged_dataset.py` from the repository root. The script reproduces the included file exactly.

## Benchmark datasets

These datasets are not included. Download them and place them in the `data/` folder of each benchmark.

| Benchmark folder | Dataset | File(s) to place in `data/` |
|---|---|---|
| `benchmarks/dataset1_hannousse2021` | Hannousse & Yahiouche (2021), link above | `dataset_B_05_2020.csv` |
| `benchmarks/dataset2_vrbancic2020` | G. Vrbančič, I. Fister Jr., V. Podgorelec. *Datasets for phishing websites detection.* Data in Brief 33:106438, 2020. [doi:10.1016/j.dib.2020.106438](https://doi.org/10.1016/j.dib.2020.106438); data: [doi:10.17632/72ptz43s9v.1](https://data.mendeley.com/datasets/72ptz43s9v/1) | `train.csv`, `test.csv`: a pre-processed (scaled, 41-feature) split of `dataset_small.csv` |
| `benchmarks/dataset3_tan2018` | C. L. Tan. *Phishing Dataset for Machine Learning: Feature Evaluation.* Mendeley Data, 2018. [doi:10.17632/h3cgnj8hft.1](https://data.mendeley.com/datasets/h3cgnj8hft/1) | `Phishing_Legitimate_full.arff` |
