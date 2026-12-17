"""
Fake News Detection Project using Machine Learning
Author: Aj

End-to-end NLP & Machine Learning pipeline for classifying news articles as REAL or FAKE:
1. Data Acquisition & Exploratory Data Analysis (EDA)
2. Leak-Free Cleaning & NLP Text Preprocessing (NLTK tokenization, stop-word removal, lemmatization)
3. Feature Extraction (TF-IDF unigrams + bigrams) & Feature Selection (Chi-Squared SelectKBest)
4. Model Building, 5-Fold Cross-Validation & Hyperparameter Tuning (GridSearchCV)
   - Multinomial Naive Bayes
   - Logistic Regression
   - Linear SVM (LinearSVC)
   - Passive Aggressive Classifier
   - Random Forest Classifier
5. Unseen Test Evaluation, Title-Only vs. Full-Text Ablation & Real-World Sample Inference
6. Artifact Persistence (models, metrics, diagnostic figures)
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Aj_fake_or_real_news.csv"
NLTK_DATA_DIR = BASE_DIR / "nltk_data"
FIGURES_DIR = BASE_DIR / "figures"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

for directory in (FIGURES_DIR, OUTPUTS_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

if NLTK_DATA_DIR.exists():
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"REAL": "#1f77b4", "FAKE": "#d62728"}


def ensure_nltk_resources() -> None:
    """Ensure required NLTK corpora are available locally."""
    NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if str(NLTK_DATA_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DATA_DIR))
    required = [
        ("corpora/stopwords", "stopwords"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for resource_path, pkg_name in required:
        found = False
        for candidate in (resource_path, f"{resource_path}.zip"):
            try:
                nltk.data.find(candidate)
                found = True
                break
            except LookupError:
                continue
        if not found:
            nltk.download(pkg_name, download_dir=str(NLTK_DATA_DIR), quiet=True)


# ---------------------------------------------------------------------------
# 1. Data Loading & Leak-Free Cleaning
# ---------------------------------------------------------------------------
def load_and_clean_dataset(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load dataset, inspect quality issues, and remove duplicate texts to prevent leakage."""
    raw_df = pd.read_csv(csv_path)
    raw_rows = len(raw_df)
    missing_counts = raw_df.isnull().sum().to_dict()

    df = raw_df.copy()
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.upper()

    empty_body_count = int((df["text"] == "").sum())
    exact_pair_dups = int(df.duplicated(subset=["title", "text"]).sum())

    # Remove exact (title, text) duplicates first
    df = df.drop_duplicates(subset=["title", "text"], keep="first").reset_index(drop=True)

    # Remove duplicate non-empty article bodies so identical articles cannot leak across train/test
    non_empty_mask = df["text"] != ""
    dup_non_empty = df[non_empty_mask & df.duplicated(subset=["text"], keep="first")].index
    duplicate_body_removed = len(dup_non_empty)
    df = df.drop(index=dup_non_empty).reset_index(drop=True)

    df["combined_raw"] = (df["title"] + " " + df["text"]).str.strip()
    df["title_word_count"] = df["title"].str.split().str.len()
    df["body_word_count"] = df["text"].str.split().str.len()
    df["combined_word_count"] = df["combined_raw"].str.split().str.len()
    df["target"] = (df["label"] == "FAKE").astype(int)  # 0 = REAL, 1 = FAKE

    summary = {
        "raw_rows": raw_rows,
        "missing_values": {k: int(v) for k, v in missing_counts.items()},
        "empty_body_rows_raw": empty_body_count,
        "exact_pair_duplicates_removed": exact_pair_dups,
        "duplicate_non_empty_bodies_removed": int(duplicate_body_removed),
        "clean_rows": len(df),
        "label_counts_raw": {k: int(v) for k, v in raw_df["label"].value_counts().items()},
        "label_counts_clean": {k: int(v) for k, v in df["label"].value_counts().items()},
    }
    return df, summary


# ---------------------------------------------------------------------------
# 2. NLP Text Preprocessing
# ---------------------------------------------------------------------------
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_PATTERN = re.compile(r"<.*?>")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
MULTISPACE_PATTERN = re.compile(r"\s+")


class TextPreprocessor:
    """Clean, tokenize, remove stop words, and lemmatize news text."""

    def __init__(self) -> None:
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        text = text.lower()
        text = URL_PATTERN.sub(" ", text)
        text = HTML_PATTERN.sub(" ", text)
        text = NON_ALPHA_PATTERN.sub(" ", text)
        text = MULTISPACE_PATTERN.sub(" ", text).strip()
        tokens = word_tokenize(text)
        processed = [
            self.lemmatizer.lemmatize(tok)
            for tok in tokens
            if len(tok) > 2 and tok not in self.stop_words
        ]
        return " ".join(processed)

    def transform_series(self, series: pd.Series) -> pd.Series:
        return series.fillna("").astype(str).apply(self.clean_text)


# ---------------------------------------------------------------------------
# 3. Exploratory Data Analysis Plots
# ---------------------------------------------------------------------------
def generate_eda_plots(df: pd.DataFrame) -> None:
    """Generate class distribution and word-count distribution figures."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Class balance
    counts = df["label"].value_counts().reindex(["REAL", "FAKE"])
    bars = axes[0].bar(counts.index, counts.values, color=[PALETTE["REAL"], PALETTE["FAKE"]], width=0.55)
    axes[0].set_title("Class Distribution After Deduplication", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Articles")
    axes[0].set_ylim(0, max(counts.values) * 1.15)
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / len(df)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 40,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # Word count distribution (clipped at 98th percentile for visual clarity)
    upper = int(df["combined_word_count"].quantile(0.98))
    for lbl in ["REAL", "FAKE"]:
        subset = df.loc[df["label"] == lbl, "combined_word_count"].clip(upper=upper)
        sns.kdeplot(subset, ax=axes[1], label=lbl, color=PALETTE[lbl], fill=True, alpha=0.28, linewidth=2)
    axes[1].set_title("Article Word Count Distribution (Clipped at 98th Pct)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Word Count (Title + Body)")
    axes[1].set_ylabel("Density")
    axes[1].legend(title="Class")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "Aj_eda_distributions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Feature Selection Analysis (TF-IDF + Chi-Squared)
# ---------------------------------------------------------------------------
def analyze_feature_selection(
    X_train_clean: pd.Series,
    y_train: np.ndarray,
    X_test_clean: pd.Series,
    y_test: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate Chi-Squared SelectKBest feature counts and extract top discriminative n-grams."""
    vec = TfidfVectorizer(ngram_range=(1, 2), max_df=0.7, min_df=3, sublinear_tf=True)
    X_tr_tfidf = vec.fit_transform(X_train_clean)
    X_te_tfidf = vec.transform(X_test_clean)
    vocab_size = X_tr_tfidf.shape[1]
    feature_names = np.array(vec.get_feature_names_out())

    # Top informative features by chi2 + directional class association (mean TF-IDF difference)
    chi2_scores, _ = chi2(X_tr_tfidf, y_train)
    mean_fake = np.asarray(X_tr_tfidf[y_train == 1].mean(axis=0)).ravel()
    mean_real = np.asarray(X_tr_tfidf[y_train == 0].mean(axis=0)).ravel()
    diff = mean_fake - mean_real

    top_fake_idx = np.argsort(np.where(diff > 0, chi2_scores, -1))[::-1][:15]
    top_real_idx = np.argsort(np.where(diff < 0, chi2_scores, -1))[::-1][:15]

    top_fake_features = [
        {"term": str(feature_names[i]), "chi2": round(float(chi2_scores[i]), 2)} for i in top_fake_idx
    ]
    top_real_features = [
        {"term": str(feature_names[i]), "chi2": round(float(chi2_scores[i]), 2)} for i in top_real_idx
    ]

    # Plot top 15 features per class
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fake_df = pd.DataFrame(top_fake_features).iloc[::-1]
    real_df = pd.DataFrame(top_real_features).iloc[::-1]

    axes[0].barh(real_df["term"], real_df["chi2"], color=PALETTE["REAL"])
    axes[0].set_title("Top 15 Predictive N-grams for REAL News (Chi-Squared)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Chi-Squared Score")

    axes[1].barh(fake_df["term"], fake_df["chi2"], color=PALETTE["FAKE"])
    axes[1].set_title("Top 15 Predictive N-grams for FAKE News (Chi-Squared)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Chi-Squared Score")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "Aj_top_chi2_features.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Feature selection ablation across K values with LinearSVC & LogisticRegression
    k_candidates = [1000, 2500, 5000, 10000, 20000, vocab_size]
    ablation_rows: list[dict[str, Any]] = []
    for k in k_candidates:
        if k < vocab_size:
            selector = SelectKBest(chi2, k=k)
            X_tr_k = selector.fit_transform(X_tr_tfidf, y_train)
            X_te_k = selector.transform(X_te_tfidf)
        else:
            X_tr_k, X_te_k = X_tr_tfidf, X_te_tfidf

        svm = LinearSVC(C=1.0, random_state=RANDOM_STATE)
        svm.fit(X_tr_k, y_train)
        svm_pred = svm.predict(X_te_k)

        lr = LogisticRegression(alpha=0.5, max_iter=1000, random_state=RANDOM_STATE)
        lr.fit(X_tr_k, y_train)
        lr_pred = lr.predict(X_te_k)

        ablation_rows.append(
            {
                "k_features": int(k),
                "is_full_vocab": bool(k == vocab_size),
                "linear_svc_f1": round(float(f1_score(y_test, svm_pred)), 4),
                "linear_svc_acc": round(float(accuracy_score(y_test, svm_pred)), 4),
                "logreg_f1": round(float(f1_score(y_test, lr_pred)), 4),
                "logreg_acc": round(float(accuracy_score(y_test, lr_pred)), 4),
            }
        )

    # Plot feature selection curve
    abl_df = pd.DataFrame(ablation_rows)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x_labels = [f"{r['k_features']:,}" + (" (All)" if r["is_full_vocab"] else "") for r in ablation_rows]
    ax.plot(x_labels, abl_df["linear_svc_f1"] * 100, marker="o", linewidth=2.2, label="Linear SVM (F1 %)")
    ax.plot(x_labels, abl_df["logreg_f1"] * 100, marker="s", linewidth=2.2, label="Logistic Regression (F1 %)")
    ax.set_title("Chi-Squared Feature Selection Ablation (Test F1-Score)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of Selected TF-IDF Features (K)")
    ax.set_ylabel("F1-Score (%)")
    ax.legend()
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "Aj_feature_selection_ablation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    feature_info = {
        "full_tfidf_vocab_size": int(vocab_size),
        "top_real_features": top_real_features,
        "top_fake_features": top_fake_features,
    }
    return feature_info, ablation_rows


# ---------------------------------------------------------------------------
# 5. Model Building, Cross-Validation & Hyperparameter Tuning
# ---------------------------------------------------------------------------
def build_and_evaluate_models(
    X_train: pd.Series,
    y_train: np.ndarray,
    X_test: pd.Series,
    y_test: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any], Pipeline]:
    """Train, cross-validate, tune, and evaluate five classification models."""
    base_tfidf = lambda: TfidfVectorizer(ngram_range=(1, 2), max_df=0.7, min_df=3, sublinear_tf=True)

    # Candidate pipelines
    candidates: dict[str, Pipeline] = {
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", base_tfidf()),
            ("clf", MultinomialNB(alpha=0.2)),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", base_tfidf()),
            ("clf", LogisticRegression(alpha=1.0 / 3.0, max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Passive-Aggressive (SGD PA-I)": Pipeline([
            ("tfidf", base_tfidf()),
            (
                "clf",
                SGDClassifier(
                    loss="hinge",
                    penalty=None,
                    learning_rate="pa1",
                    eta0=0.5,
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),
        "Linear SVM": Pipeline([
            ("tfidf", base_tfidf()),
            ("clf", LinearSVC(C=1.0, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("tfidf", base_tfidf()),
            ("select", SelectKBest(chi2, k=10000)),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results: list[dict[str, Any]] = []
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    cms: dict[str, np.ndarray] = {}

    for name, pipe in candidates.items():
        t0 = time.perf_counter()
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1"],
            n_jobs=-1,
        )
        pipe.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        y_pred = pipe.predict(X_test)
        if hasattr(pipe.named_steps["clf"], "predict_proba"):
            y_score = pipe.predict_proba(X_test)[:, 1]
        else:
            y_score = pipe.decision_function(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred))
        auc = float(roc_auc_score(y_test, y_score))

        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_data[name] = (fpr, tpr, auc)
        cms[name] = confusion_matrix(y_test, y_pred)

        results.append(
            {
                "Model": name,
                "CV_Accuracy": round(float(cv_scores["test_accuracy"].mean()), 4),
                "CV_F1": round(float(cv_scores["test_f1"].mean()), 4),
                "Test_Accuracy": round(acc, 4),
                "Test_Precision": round(prec, 4),
                "Test_Recall": round(rec, 4),
                "Test_F1": round(f1, 4),
                "Test_ROC_AUC": round(auc, 4),
                "Train_CV_Time_s": round(train_time, 2),
            }
        )

    # Hyperparameter tuning with GridSearchCV on top linear SVM pipeline
    svm_grid_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(sublinear_tf=True, min_df=3)),
        ("select", SelectKBest(chi2)),
        ("clf", LinearSVC(random_state=RANDOM_STATE)),
    ])
    param_grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__max_df": [0.7, 0.85],
        "select__k": [15000, "all"],
        "clf__C": [0.5, 1.0, 2.0],
    }
    grid = GridSearchCV(
        svm_grid_pipe,
        param_grid=param_grid,
        cv=3,
        scoring="f1",
        n_jobs=-1,
        verbose=0,
    )
    t0 = time.perf_counter()
    grid.fit(X_train, y_train)
    tune_time = time.perf_counter() - t0

    # Wrap best LinearSVC in CalibratedClassifierCV so saved model supports predict_proba cleanly
    best_params = grid.best_params_
    best_tfidf = TfidfVectorizer(
        ngram_range=best_params["tfidf__ngram_range"],
        max_df=best_params["tfidf__max_df"],
        min_df=3,
        sublinear_tf=True,
    )
    best_steps: list[tuple[str, Any]] = [("tfidf", best_tfidf)]
    if best_params["select__k"] != "all":
        best_steps.append(("select", SelectKBest(chi2, k=best_params["select__k"])))
    best_steps.append(
        ("clf", CalibratedClassifierCV(LinearSVC(C=best_params["clf__C"], random_state=RANDOM_STATE), cv=5))
    )
    best_pipeline = Pipeline(best_steps)
    best_pipeline.fit(X_train, y_train)

    y_pred_tuned = best_pipeline.predict(X_test)
    y_prob_tuned = best_pipeline.predict_proba(X_test)[:, 1]
    tuned_report = classification_report(y_test, y_pred_tuned, target_names=["REAL", "FAKE"], output_dict=True)

    results_df = pd.DataFrame(results).sort_values("Test_F1", ascending=False).reset_index(drop=True)

    # Plot Model Comparison bar chart
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    melt_df = results_df.melt(
        id_vars="Model",
        value_vars=["Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1"],
        var_name="Metric",
        value_name="Score",
    )
    melt_df["Metric"] = melt_df["Metric"].str.replace("Test_", "")
    melt_df["Score"] = melt_df["Score"] * 100
    sns.barplot(data=melt_df, x="Model", y="Score", hue="Metric", ax=ax, palette="Set2")
    ax.set_title("Model Performance Comparison on Unseen Test Set", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_xlabel("")
    ax.set_ylim(75, 100)
    plt.xticks(rotation=15)
    plt.legend(title="Metric", loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "Aj_model_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Plot ROC Curves
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    for name, (fpr, tpr, auc) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2.0, label=f"{name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Random Chance (AUC = 0.5000)")
    ax.set_title("ROC Curves Across Candidate Classifiers", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate (REAL misclassified as FAKE)")
    ax.set_ylabel("True Positive Rate (FAKE correctly detected)")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "Aj_roc_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Plot Confusion Matrices for Top 4 models
    top4_models = results_df["Model"].head(4).tolist()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5))
    for ax, m_name in zip(axes.ravel(), top4_models):
        cm = cms[m_name]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["REAL", "FAKE"],
            yticklabels=["REAL", "FAKE"],
            ax=ax,
            annot_kws={"size": 12, "weight": "bold"},
        )
        m_acc = results_df.loc[results_df["Model"] == m_name, "Test_Accuracy"].values[0] * 100
        ax.set_title(f"{m_name} (Acc: {m_acc:.2f}%)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "Aj_confusion_matrices.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    tuning_summary = {
        "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in best_params.items()},
        "grid_best_cv_f1": round(float(grid.best_score_), 4),
        "grid_search_time_s": round(tune_time, 2),
        "tuned_calibrated_test_metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred_tuned)), 4),
            "precision": round(float(precision_score(y_test, y_pred_tuned)), 4),
            "recall": round(float(recall_score(y_test, y_pred_tuned)), 4),
            "f1": round(float(f1_score(y_test, y_pred_tuned)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob_tuned)), 4),
        },
        "tuned_confusion_matrix": confusion_matrix(y_test, y_pred_tuned).tolist(),
        "tuned_classification_report": tuned_report,
    }
    return results_df, tuning_summary, best_pipeline


# ---------------------------------------------------------------------------
# 6. Real-World / Ablation Diagnostics
# ---------------------------------------------------------------------------
def run_ablation_and_realworld_checks(
    df: pd.DataFrame,
    preprocessor: TextPreprocessor,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    best_pipeline: Pipeline,
) -> dict[str, Any]:
    """Check Title-Only vs. Body-Only vs. Combined performance and run unseen custom examples."""
    y_train = df.loc[train_idx, "target"].values
    y_test = df.loc[test_idx, "target"].values

    ablation_inputs = {
        "Title Only": preprocessor.transform_series(df["title"]),
        "Body Only": preprocessor.transform_series(df["text"]),
        "Title + Body (Combined)": df["clean_text"],
    }
    input_ablation = []
    for label, series in ablation_inputs.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_df=0.7, min_df=3, sublinear_tf=True)),
            ("clf", LinearSVC(C=1.0, random_state=RANDOM_STATE)),
        ])
        pipe.fit(series.iloc[train_idx], y_train)
        pred = pipe.predict(series.iloc[test_idx])
        input_ablation.append(
            {
                "input_scope": label,
                "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "f1": round(float(f1_score(y_test, pred)), 4),
            }
        )

    # Unseen real-world style sample headlines/articles
    unseen_samples = [
        {
            "expected_context": "Factual US political reporting (in-domain)",
            "text": (
                "WASHINGTON — Senate lawmakers debated a bipartisan infrastructure and budget bill on Tuesday, "
                "with Republican and Democratic leaders trading proposals over federal spending caps ahead of "
                "next week's committee vote."
            ),
        },
        {
            "expected_context": "Factual economic reporting (in-domain)",
            "text": (
                "WASHINGTON — The Federal Reserve held its benchmark interest rate steady on Wednesday, "
                "citing gradual progress toward its 2 percent inflation target while noting that economic "
                "activity and labor market conditions remain solid, officials said in a written statement."
            ),
        },
        {
            "expected_context": "Sensationalist conspiracy / clickbait (fake)",
            "text": (
                "BREAKING SHOCKING TRUTH: Secret underground bankers caught hiding cure for every disease "
                "while mainstream media lies to cover up massive global conspiracy! Share before they delete this!"
            ),
        },
        {
            "expected_context": "Fabricated sensational claim (fake)",
            "text": (
                "EXPOSED: Anonymous insider reveals government will shut down the entire internet next Friday "
                "to force citizens into digital microchips, sources on social media claim."
            ),
        },
        {
            "expected_context": "Out-of-domain factual science news (stress test)",
            "text": (
                "Scientists at the European Space Agency confirmed that the satellite completed its orbital "
                "calibration maneuver on Tuesday and began transmitting atmospheric telemetry data to ground stations."
            ),
        },
    ]

    sample_predictions = []
    for item in unseen_samples:
        cleaned = preprocessor.clean_text(item["text"])
        pred_label = int(best_pipeline.predict([cleaned])[0])
        probs = best_pipeline.predict_proba([cleaned])[0]
        sample_predictions.append(
            {
                "snippet": item["text"][:110] + "...",
                "expected_context": item["expected_context"],
                "predicted_label": "FAKE" if pred_label == 1 else "REAL",
                "prob_real": round(float(probs[0]), 4),
                "prob_fake": round(float(probs[1]), 4),
            }
        )

    return {
        "input_scope_ablation": input_ablation,
        "unseen_sample_predictions": sample_predictions,
    }


def predict_news(
    text: str,
    title: str = "",
    verify_live: bool = True,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Predict REAL, FAKE, or UNCERTAIN combining the trained ML model and optional live 2026 news verification."""
    ensure_nltk_resources()
    path = model_path or (MODELS_DIR / "Aj_best_fake_news_model.pkl")
    bundle = joblib.load(path)
    preprocessor = TextPreprocessor()
    combined = f"{title} {text}".strip()
    cleaned = preprocessor.clean_text(combined)
    pred = int(bundle.predict([cleaned])[0])
    probs = bundle.predict_proba([cleaned])[0]
    ml_label = "FAKE" if pred == 1 else "REAL"
    result: dict[str, Any] = {
        "label": ml_label,
        "ml_label": ml_label,
        "confidence_real": round(float(probs[0]), 4),
        "confidence_fake": round(float(probs[1]), 4),
    }
    if verify_live:
        from Aj_live_verifier import fetch_live_news_evidence, fuse_verdict

        live_ev = fetch_live_news_evidence(text=text, title=title)
        fused = fuse_verdict(float(probs[0]), float(probs[1]), len(combined.split()), live_ev)
        result["label"] = fused["final_label"]
        result["verdict_reason"] = fused["verdict_reason"]
        result["live_evidence"] = live_ev
    return result


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 72)
    print("Fake News Detection ML Pipeline — Author: Aj")
    print("=" * 72)

    ensure_nltk_resources()

    # 1. Load & clean data
    df, data_summary = load_and_clean_dataset(DATA_PATH)
    print(f"Loaded {data_summary['raw_rows']:,} raw rows -> {data_summary['clean_rows']:,} clean unique articles.")
    print("Clean label distribution:", data_summary["label_counts_clean"])

    # 2. EDA Plots
    generate_eda_plots(df)

    # 3. NLP Preprocessing
    print("Running NLTK text preprocessing (tokenization, stop-word removal, lemmatization)...")
    t0 = time.perf_counter()
    preprocessor = TextPreprocessor()
    df["clean_text"] = preprocessor.transform_series(df["combined_raw"])
    prep_time = time.perf_counter() - t0
    print(f"Preprocessing completed in {prep_time:.2f}s.")

    # 4. Stratified 80/20 Train/Test Split
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=df["target"].values,
        random_state=RANDOM_STATE,
    )
    X_train = df.loc[train_idx, "clean_text"]
    y_train = df.loc[train_idx, "target"].values
    X_test = df.loc[test_idx, "clean_text"]
    y_test = df.loc[test_idx, "target"].values
    print(f"Train size: {len(train_idx):,} | Unseen Test size: {len(test_idx):,}")

    # 5. Feature Selection Analysis
    print("Analyzing TF-IDF + Chi-Squared feature selection...")
    feature_info, feat_ablation = analyze_feature_selection(X_train, y_train, X_test, y_test)

    # 6. Train, Cross-Validate, Tune & Evaluate Models
    print("Training and cross-validating 5 models + GridSearchCV tuning...")
    results_df, tuning_summary, best_pipeline = build_and_evaluate_models(X_train, y_train, X_test, y_test)
    print("\nModel Comparison Results:")
    print(results_df.to_string(index=False))

    # 7. Input Scope Ablation & Unseen Real-World Sample Inference
    print("\nRunning input-scope ablation and unseen real-world inference checks...")
    diagnostics = run_ablation_and_realworld_checks(df, preprocessor, train_idx, test_idx, best_pipeline)

    # 8. Save Artifacts
    model_out = MODELS_DIR / "Aj_best_fake_news_model.pkl"
    joblib.dump(best_pipeline, model_out)
    results_df.to_csv(OUTPUTS_DIR / "Aj_model_comparison.csv", index=False)

    full_summary = {
        "author": "Aj",
        "dataset": data_summary,
        "preprocessing_time_s": round(prep_time, 2),
        "split": {"train_size": int(len(train_idx)), "test_size": int(len(test_idx)), "test_ratio": 0.20},
        "feature_selection": {
            **feature_info,
            "k_ablation": feat_ablation,
        },
        "model_comparison": results_df.to_dict(orient="records"),
        "tuning_and_best_model": tuning_summary,
        "diagnostics": diagnostics,
    }
    with open(OUTPUTS_DIR / "Aj_metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)

    print(f"\nSaved best model to: {model_out}")
    print(f"Saved metrics summary to: {OUTPUTS_DIR / 'Aj_metrics_summary.json'}")
    print("Tuned Calibrated Linear SVM Test Metrics:", tuning_summary["tuned_calibrated_test_metrics"])


if __name__ == "__main__":
    main()
