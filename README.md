# Phishing Website Detection with Multi-Feature Extraction and Ensemble Learning

[![Paper: IEEE ICCIT 2024](https://img.shields.io/badge/Paper-IEEE%20ICCIT%202024-00629B)](https://doi.org/10.1109/ICCIT64611.2024.11021929)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code and data for the paper:

> **Sadia Islam Nova, Annesha Das, Ashim Dey.** *Multi-Feature Extraction-Based Phishing Website Detection Using Ensemble Learning.* 2024 27th International Conference on Computer and Information Technology (ICCIT), IEEE, pp. 861–866. [doi:10.1109/ICCIT64611.2024.11021929](https://doi.org/10.1109/ICCIT64611.2024.11021929)

Phishing sites copy real websites to steal passwords and payment details. This project classifies a URL as **phishing** or **legitimate**. It merges two public URL datasets into one corpus of **107,343 URLs** and extracts **35 features in five categories**. Three feature-selection strategies are compared across **8 machine-learning and 4 deep-learning models**. The best result comes from a weighted soft-voting ensemble of Random Forest, XGBoost and CatBoost.

## About this code release

The notebooks used to prepare the final, published version of the paper were not preserved. This repository was rebuilt from the code I used for my BSc thesis defence at CUET (June 2024) and organised to follow the methods described in the published paper. The notebooks keep their original saved outputs; only file paths were updated and warning messages removed.

To check how closely this code matches the paper, I re-ran Table III with the settings reported in the paper ([`src/reproduce_table3.py`](src/reproduce_table3.py)). The main result is reproduced: the proposed ensemble reaches **88.90% accuracy with all 35 features** and **88.88% with the 22 RFECV-selected features** described in the paper. The remaining differences from the paper are listed under [Differences from the published paper](#differences-from-the-published-paper).

## Highlights

- **Unified dataset:** 107,343 labelled URLs from PhishStorm and Hannousse & Yahiouche, balanced 50/50
- **Features:** 35 hand-crafted features: NLP-based, address-based, abnormal, domain and HTML/JavaScript
- **Best model:** RF + XGBoost + CatBoost ensemble with **88.90% accuracy, 90.16% precision, 87.56% recall and 88.84% F1**
- **Other datasets:** the same ensemble reaches **97.98%, 96.11% and 98.80%** on three other public phishing datasets

## Pipeline

```mermaid
flowchart LR
    A["PhishStorm<br/>96,005 URLs"] --> C["Merge + clean<br/>107,343 URLs"]
    B["Hannousse & Yahiouche<br/>11,430 URLs"] --> C
    C --> D["Extract 35 features<br/>5 categories"]
    D --> E["Feature selection<br/>none / importance / MI / RFECV"]
    E --> F["8 ML + 4 DL models"]
    F --> G["Weighted ensemble<br/>RF + XGBoost + CatBoost"]
```

## Features

| Category | Count | Examples |
|---|---:|---|
| NLP-based (lexical) | 15 | word count, average/longest word length, digit count, special characters, adjacent-word statistics |
| Address-based | 10 | `@` symbol, IP address in URL, URL shortener, prefix/suffix `-`, number of sub-domains, URL length |
| HTML / JavaScript | 5 | redirect, `onmouseover`, right-click disabled, pop-up window, iframe |
| Domain | 4 | Google index, page rank, domain age, DNS record |
| Abnormal | 1 | request URL |

All feature code is in [`notebooks/01_feature_extraction.ipynb`](notebooks/01_feature_extraction.ipynb).

## Results

All models use the same random 70/30 train/test split (`random_state=42`: 75,140 training and 32,203 test URLs).

### Machine learning (Table III of the paper, [notebook 07](notebooks/07_ml_rfecv_ensemble.ipynb))

| Model | Accuracy (%) |
|---|---:|
| **Ensemble (RF + XGBoost + CatBoost)** | **88.90** |
| XGBoost | 88.56 |
| Random Forest | 88.50 |
| CatBoost | 88.12 |
| Gradient Boosting | 86.02 |
| Decision Tree | 84.91 |
| AdaBoost | 80.89 |
| Logistic Regression | 78.41 |
| Gaussian Naive Bayes | 65.96 |

The ensemble averages the predicted phishing probability with weights 0.35 (XGBoost), 0.30 (CatBoost) and 0.35 (Random Forest), then thresholds at 0.5.

<p align="center">
  <img src="figures/confusion_matrix_ensemble.png" alt="Confusion matrix of the ensemble on 32,203 test URLs: 14,407 true negatives, 1,553 false positives, 2,021 false negatives, 14,222 true positives" width="440">
  <img src="figures/feature_importance_top20.png" alt="Top 20 feature importances; lexical URL features such as adjacent word count, standard deviation of word length and URL length rank highest" width="440">
</p>

The lexical (NLP-based) URL features carry most of the signal. A later RFECV run ([notebook 08](notebooks/08_ml_rfecv_16_features.ipynb)) kept only **16 of the 35 features** and reached **88.96%**, the same accuracy with less than half the features.

### Deep learning ([notebooks/deep_learning](notebooks/deep_learning))

Test accuracy (%) for each feature set:

| Model | All features | Feature importance | Mutual information | RFECV |
|---|---:|---:|---:|---:|
| CNN1D + BiLSTM | **87.08** | 86.46 | 87.04 | 86.97 |
| CNN1D + BiGRU | 86.73 | 86.99 | 86.90 | 86.71 |
| LSTM | 85.93 | 85.72 | 85.89 | 86.08 |
| GRU | 85.48 | 84.21 | 85.97 | 86.09 |

On these tabular features, the tree ensemble beats every deep model by about two points.

### Other public datasets ([benchmarks](benchmarks))

Table IV of the paper compares the ensemble with the best previously reported results (Adane et al.) on each dataset:

| Dataset | Records | Previous F1 (%) | Previous Acc. (%) | **Ours F1 (%)** | **Ours Acc. (%)** |
|---|---:|---:|---:|---:|---:|
| DS-1: Hannousse & Yahiouche (2021) | 11,430 | 97.88 | 97.90 | **97.93** | **97.98** |
| DS-2: Vrbančič et al. (2020), *small* | 58,645 | 95.04 | 95.73 | **96.31** | **96.11** |
| DS-3: Tan (2018) | 10,000 | 98.71 | 98.78 | **98.81** | **98.80** |

Each of these datasets comes with its own feature set, including page-content and domain features. The scores are therefore not directly comparable with the unified dataset above.

## Reproducing Table III

[`src/reproduce_table3.py`](src/reproduce_table3.py) re-runs every model in Table III with the settings from the paper and the library versions pinned in `requirements.txt`. The full output for all nine models is in [`results/table3_reproduction.md`](results/table3_reproduction.md).

| Ensemble (RF + XGBoost + CatBoost) | Precision (%) | Recall (%) | F1 (%) | Accuracy (%) |
|---|---:|---:|---:|---:|
| Paper (Table III) | 90.16 | 87.56 | 88.84 | 88.90 |
| Re-run, all 35 features | 90.16 | 87.56 | 88.84 | 88.90 |
| Re-run, 22 RFECV features | 90.12 | 87.56 | 88.82 | 88.88 |

With all 35 features, the re-run matches the paper exactly for the ensemble, XGBoost, Gradient Boosting, AdaBoost, Logistic Regression and Naive Bayes. Random Forest and CatBoost match in accuracy and F1 (see difference 2 below). The Decision Tree differs slightly because the original code had no fixed seed.

## Differences from the published paper

While rebuilding the code, I compared it carefully with the paper. These are the differences I found:

1. **Feature set for Table III.** The paper describes 22 features selected by RFECV (Fig. 3, [notebook 07a](notebooks/07a_rfecv_22_features_fig3.ipynb)). In the recovered notebook, the machine-learning models and the ensemble were trained on all 35 features; the deep-learning models used the 22 features. Re-running with the 22 features gives **88.88%** for the ensemble, compared with 88.90% in the paper.
2. **Precision and recall of Random Forest and CatBoost.** In the recovered notebook, these two values were calculated from XGBoost's predictions by mistake, which is why Table III shows the same 89.58% / 87.50% for all three models. The correct values are 89.52% / 87.43% for Random Forest and 90.59% / 85.32% for CatBoost. Their F1 scores and accuracies in the paper are correct.
3. **Pre-processing and tuning.** The paper mentions outlier removal and tuning of Logistic Regression and the Decision Tree. The recovered code only removes the 92 URLs with missing labels and uses the default settings for these two models.
4. **Decision Tree seed.** The original Decision Tree had no fixed random seed, so its result varies slightly between runs (about 84.7–84.9%). The re-run script fixes the seed.
5. **Table II.** The class counts in Table II come from an earlier split that still contained the 92 unlabelled URLs. The test set actually used by the models has 15,960 non-phishing and 16,243 phishing URLs, which matches the confusion matrix in Fig. 4.

None of these differences changes the paper's conclusion: the RF + XGBoost + CatBoost ensemble remains the best model, at 88.88–88.90% accuracy.

## Repository structure

```
phishing-website-detection/
├── data/
│   ├── merged_url.csv          # 107,435 raw URLs + labels (before cleaning)
│   ├── final_data.csv          # 107,343 URLs × 35 features + label
│   └── README.md               # sources, licences, column descriptions
├── src/
│   ├── build_merged_dataset.py # rebuilds merged_url.csv from the two raw datasets
│   └── reproduce_table3.py     # re-runs Table III of the paper
├── results/
│   └── table3_reproduction.md  # output of reproduce_table3.py
├── notebooks/
│   ├── 01_feature_extraction.ipynb
│   ├── 02_class_distribution.ipynb
│   ├── 03_correlation_heatmap.ipynb
│   ├── 04_ml_all_features.ipynb
│   ├── 05_ml_feature_importance.ipynb
│   ├── 06_ml_mutual_information.ipynb
│   ├── 07_ml_rfecv_ensemble.ipynb      # Table III and Fig. 4 of the paper
│   ├── 07a_rfecv_22_features_fig3.ipynb # 22 selected features, Fig. 3 of the paper
│   ├── 08_ml_rfecv_16_features.ipynb   # later re-run with 16 features
│   └── deep_learning/                  # LSTM, GRU, CNN1D+BiGRU, CNN1D+BiLSTM
├── benchmarks/                         # same ensemble on three other datasets
│   ├── dataset1_hannousse2021/
│   ├── dataset2_vrbancic2020/
│   └── dataset3_tan2018/
├── figures/
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## How to run

```bash
git clone https://github.com/1804091Sadia/phishing-website-detection.git
cd phishing-website-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

To re-run Table III of the paper (about 10 minutes on a laptop):

```bash
python src/reproduce_table3.py
```

`data/final_data.csv` is included, so you can also open the notebooks from **04** onwards. Notebooks 05–07 write the feature-subset files that the deep-learning notebooks read.

To rebuild everything from the raw data, download the two source datasets into `data/raw/` (see [`data/README.md`](data/README.md)), then run:

```bash
python src/build_merged_dataset.py
```

Then run notebook 01. Feature extraction makes network requests (WHOIS, Google search, favicon fetches) for every URL, so it is slow.

## Notes on the code and data

- The notebooks are the original research notebooks with their saved outputs. Only file paths were changed and warning messages removed. Some cells were run out of order during the original work, so the run numbers ([1], [2], …) are not always sequential. For a clean, top-to-bottom re-run of Table III, use `src/reproduce_table3.py`.
- The deep-learning notebooks were run on Google Colab (GPU). In `dl_rfecv.ipynb`, Colab cleared the cell run numbers when the session was reset, but all outputs are preserved.
- The deep-learning models train for up to 50 epochs with early stopping (patience 5, best weights restored), so each model stops at a different epoch. The LSTM in `dl_mutual_information.ipynb` was trained for a fixed 20 epochs without early stopping.
- The RFECV step uses a Random Forest without a fixed seed, so the selected subset changes between runs. The run behind Fig. 3 of the paper selected 22 features (notebook 07a). Notebook 07 kept all 35, and a later run (notebook 08) kept 16.
- The domain and HTML/JavaScript features depend on live lookups at extraction time. In the released `final_data.csv`, `google_index`, `age_of_domain`, `dns_record`, `favicon`, `on_mouseover`, `RightClick` and `popUpWindow` hold a single value for every URL. The models therefore learn mainly from the URL-string features, which matches the feature-importance plot. Rebuilding these features with live WHOIS/DNS and page-content crawling is the main item of future work.

## Future work

- Recompute WHOIS, DNS and page-content features with a live crawler, and measure how much they add to the lexical features
- Test robustness against adversarially crafted URLs (typosquatting, homoglyphs)
- Character-level and Transformer models on the raw URL string
- A lightweight browser extension or network-gateway filter for real-time detection

## Citation

If you use this code or dataset, please cite:

```bibtex
@inproceedings{nova2024phishing,
  title     = {Multi-Feature Extraction-Based Phishing Website Detection Using Ensemble Learning},
  author    = {Nova, Sadia Islam and Das, Annesha and Dey, Ashim},
  booktitle = {2024 27th International Conference on Computer and Information Technology (ICCIT)},
  pages     = {861--866},
  year      = {2024},
  publisher = {IEEE},
  doi       = {10.1109/ICCIT64611.2024.11021929}
}
```

Please also cite the original datasets listed in [`data/README.md`](data/README.md).

## Authors

- **Sadia Islam Nova**, Department of CSE, Chittagong University of Engineering & Technology (CUET). [Portfolio](https://1804091sadia.github.io/) · [Google Scholar](https://scholar.google.com/citations?user=8EyEEboAAAAJ) · [LinkedIn](https://www.linkedin.com/in/sadia-islam-nova)
- **Annesha Das**, CUET (undergraduate thesis supervisor)
- **Ashim Dey**, CUET

This work was my BSc final-year thesis at CUET, supervised by Annesha Das. After the thesis, Ashim Dey guided its preparation for publication. I presented the paper orally at IEEE ICCIT 2024 in Cox's Bazar, Bangladesh.

## License

Code: [MIT](LICENSE). The data files are derived from third-party public datasets. Their original licences and citations apply (see [`data/README.md`](data/README.md)).
