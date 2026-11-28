"""Re-run Table III of the ICCIT 2024 paper (machine-learning models and the proposed ensemble).

Settings follow the paper and the recovered notebook (notebooks/07_ml_rfecv_ensemble.ipynb):
  * data/final_data.csv, random 70/30 split (random_state=42), StandardScaler fitted on the training set
  * RF 500 trees, XGBoost 800 trees (max_depth 20), CatBoost 1000 iterations,
    GB and AdaBoost 500 estimators (learning rate 0.1), default LR and GaussianNB
  * Ensemble: P = 0.35 * P_XGB + 0.30 * P_CatB + 0.35 * P_RF, threshold 0.5

Two feature sets are evaluated:
  all35   - all 35 extracted features (what the recovered notebook used)
  paper22 - the 22 RFECV-selected features shown in Fig. 3 of the paper

The Decision Tree is given random_state=42 here; the original notebook had no seed.

Usage (from the repository root, about 5 minutes per feature set):
    python src/reproduce_table3.py              # both feature sets
    python src/reproduce_table3.py --features paper22
Results are printed and written to results/table3_reproduction.md and .json.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]

PAPER22 = [
    "double_slash_redirecting", "prefix_suffix", "sub_domains", "shortening_service", "Url_length",
    "Request_URL", "page_rank", "Redirect", "raw_word_count", "Average_Word_Length",
    "Longest_Word_Length", "Shortest_Word_Length", "Standard_Deviation", "Digit_Count",
    "Subdomain_Count", "Length", "www_com", "Special_Character", "Consecutive_Character_Repeat",
    "Adjacent Word Count", "Average Adjacent Word Length", "Separated Word Count",
]

# Table III of the paper: precision, recall, F1, accuracy (%)
PAPER = {
    "LR": (84.60, 69.94, 76.58, 78.41), "DT": (85.37, 84.58, 84.97, 84.91),
    "GB": (88.74, 82.79, 85.66, 86.02), "NB": (97.16, 33.49, 49.81, 65.96),
    "AdaB": (85.94, 74.27, 79.68, 80.89), "RF": (89.58, 87.50, 88.47, 88.50),
    "CatB": (89.58, 87.50, 87.88, 88.12), "XGB": (89.58, 87.50, 88.53, 88.56),
    "Ensemble": (90.16, 87.56, 88.84, 88.90),
}
NAMES = {"LR": "Logistic Regression", "DT": "Decision Tree", "GB": "Gradient Boosting",
         "NB": "Naive Bayes", "AdaB": "AdaBoost", "RF": "Random Forest", "CatB": "CatBoost",
         "XGB": "XGBoost", "Ensemble": "Ensemble (RF + XGB + CatB)"}


def pct(x):
    """Percent with two decimals."""
    return round(x * 100, 2)


def same(paper_value, x):
    """The paper sometimes rounds and sometimes cuts off the second decimal, so allow 0.01."""
    return abs(paper_value - x * 100) < 0.01 + 1e-9


def run(features, label):
    df = pd.read_csv(ROOT / "data" / "final_data.csv")
    X, y = df[features], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    models = {
        "XGB": XGBClassifier(n_estimators=800, learning_rate=0.1, random_state=42, max_depth=20,
                             min_child_weight=1, gamma=0, subsample=1, colsample_bytree=1,
                             objective="binary:logistic", nthread=4, scale_pos_weight=1, seed=42,
                             reg_alpha=0, reg_lambda=1, eval_metric="logloss"),
        "RF": RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1),
        "CatB": CatBoostClassifier(iterations=1000, random_seed=42, learning_rate=0.1,
                                   custom_loss=["Accuracy"], verbose=0),
        "LR": LogisticRegression(),
        "DT": DecisionTreeClassifier(random_state=42),
        "GB": GradientBoostingClassifier(n_estimators=500, learning_rate=0.1, random_state=42),
        "NB": GaussianNB(),
        "AdaB": AdaBoostClassifier(n_estimators=500, learning_rate=0.1, random_state=42),
    }

    def scores(pred):
        return {"P": precision_score(y_test, pred), "R": recall_score(y_test, pred),
                "F1": f1_score(y_test, pred), "Acc": accuracy_score(y_test, pred)}

    results, probs = {}, {}
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        results[name] = scores(model.predict(X_test))
        if name in ("XGB", "RF", "CatB"):
            probs[name] = model.predict_proba(X_test)[:, 1]
        print(f"  [{label}] {name:5s} accuracy {pct(results[name]['Acc']):.2f}%  ({time.time() - start:.0f}s)", flush=True)

    p_final = 0.35 * probs["XGB"] + 0.30 * probs["CatB"] + 0.35 * probs["RF"]
    ens_pred = (p_final > 0.5).astype(int)
    results["Ensemble"] = scores(ens_pred)
    results["Ensemble"]["confusion_matrix"] = confusion_matrix(y_test, ens_pred).tolist()
    print(f"  [{label}] Ensemble accuracy {pct(results['Ensemble']['Acc']):.2f}%", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", choices=["all35", "paper22", "both"], default="both")
    args = parser.parse_args()

    all35 = [c for c in pd.read_csv(ROOT / "data" / "final_data.csv", nrows=1).columns if c not in ("url", "label")]
    sets = {"all35": all35, "paper22": PAPER22}
    chosen = ["all35", "paper22"] if args.features == "both" else [args.features]
    runs = {}
    for key in chosen:
        print(f"Running {key} ({len(sets[key])} features)...", flush=True)
        runs[key] = run(sets[key], key)

    titles = {"all35": "Re-run, all 35 features", "paper22": "Re-run, 22 RFECV features"}

    def cell(m, k):
        r, p = runs[k][m], PAPER[m]
        vals = [(r["P"], p[0]), (r["R"], p[1]), (r["F1"], p[2]), (r["Acc"], p[3])]
        text = " / ".join(f"{pct(v):.2f}" for v, _ in vals)
        return text + (" ✓" if all(same(pv, v) for v, pv in vals) else "")

    header = "| Model | Paper (Table III) | " + " | ".join(titles[k] for k in runs) + " |"
    lines = [header, "|" + "---|" * (2 + len(runs))]
    for m in PAPER:
        p = PAPER[m]
        paper_cell = " / ".join(f"{v:.2f}" for v in p)
        lines.append(f"| {NAMES[m]} | {paper_cell} | " + " | ".join(cell(m, k) for k in runs) + " |")
    table = "\n".join(lines)
    print("\n" + table)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "table3_reproduction.md").write_text(
        "# Table III re-run\n\nGenerated by `src/reproduce_table3.py`. Each cell shows precision / recall / "
        "F1 / accuracy in %. ✓ means all four values match the paper (within 0.01, because the paper "
        "sometimes rounds and sometimes cuts off the second decimal).\n\n" + table + "\n", encoding="utf-8")
    (out / "table3_reproduction.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print(f"\nSaved {out / 'table3_reproduction.md'}")


if __name__ == "__main__":
    main()
