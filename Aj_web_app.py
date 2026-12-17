"""
Editorial Newsroom Web Application for Fake News Detection
Author: Aj

Serves an investigative-broadsheet ML Forensics UI, hybrid /api/predict
endpoint (Trained Calibrated Linear SVM + Live News Corroboration up to 2026),
and verified diagnostic figures on http://127.0.0.1:8000.
"""

from __future__ import annotations

import html
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from Aj_Fake_News_Detection import TextPreprocessor, ensure_nltk_resources
from Aj_live_verifier import fetch_live_news_evidence, fuse_verdict

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "Aj_best_fake_news_model.pkl"
METRICS_PATH = BASE_DIR / "outputs" / "Aj_metrics_summary.json"
FIGURES_DIR = BASE_DIR / "figures"
PORT = int(os.environ.get("PORT", "8000"))
HOST = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")

ALLOWED_FIGURES = {
    "Aj_model_comparison.png": "Classifier Accuracy, Precision, Recall, and F1 Comparison",
    "Aj_roc_curves.png": "Receiver Operating Characteristic (ROC) Curves",
    "Aj_confusion_matrices.png": "Confusion Matrices on 1,219 Unseen Test Articles",
    "Aj_top_chi2_features.png": "Top 15 Chi-Squared Discriminative Terms (REAL vs FAKE)",
    "Aj_feature_selection_ablation.png": "Chi-Squared Feature Selection Dimensionality Ablation",
    "Aj_eda_distributions.png": "Dataset Class Balance & Word Count Density",
}


def load_runtime_assets() -> tuple[Any, TextPreprocessor, dict[str, Any], np.ndarray, np.ndarray]:
    """Load NLTK corpora, serialized model, feature weights, and benchmark metrics."""
    ensure_nltk_resources()
    model = joblib.load(MODEL_PATH)
    preprocessor = TextPreprocessor()
    with open(METRICS_PATH, encoding="utf-8") as f:
        metrics = json.load(f)

    vec = model.named_steps["tfidf"]
    sel = model.named_steps.get("select")
    clf = model.named_steps["clf"]
    feature_names = np.array(vec.get_feature_names_out())
    if sel is not None:
        feature_names = feature_names[sel.get_support()]
    coefs = np.mean([c.estimator.coef_[0] for c in clf.calibrated_classifiers_], axis=0)
    return model, preprocessor, metrics, feature_names, coefs


MODEL, PREPROCESSOR, METRICS, FEATURE_NAMES, FEATURE_COEFS = load_runtime_assets()


def explain_prediction(cleaned_text: str, top_n: int = 6) -> dict[str, list[dict[str, Any]]]:
    """Return top positive (FAKE) and negative (REAL) n-gram contributions for a text."""
    vec = MODEL.named_steps["tfidf"]
    sel = MODEL.named_steps.get("select")
    x_vec = vec.transform([cleaned_text])
    if sel is not None:
        x_vec = sel.transform(x_vec)

    row = x_vec.tocoo()
    real_signals: list[dict[str, Any]] = []
    fake_signals: list[dict[str, Any]] = []
    for idx, val in zip(row.col, row.data):
        score = float(val * FEATURE_COEFS[idx])
        item = {"term": str(FEATURE_NAMES[idx]), "weight": round(score, 4)}
        if score > 0:
            fake_signals.append(item)
        elif score < 0:
            real_signals.append({"term": item["term"], "weight": round(abs(score), 4)})

    fake_signals.sort(key=lambda d: d["weight"], reverse=True)
    real_signals.sort(key=lambda d: d["weight"], reverse=True)
    return {"fake_signals": fake_signals[:top_n], "real_signals": real_signals[:top_n]}


def build_html_page() -> str:
    """Render the editorial broadsheet & ML forensics interface."""
    ds = METRICS["dataset"]
    fs = METRICS["feature_selection"]
    tuned = METRICS["tuning_and_best_model"]["tuned_calibrated_test_metrics"]

    model_rows = []
    for i, row in enumerate(METRICS["model_comparison"]):
        acc_pct = row["Test_Accuracy"] * 100
        model_rows.append(
            "<tr>"
            f"<th scope='row'>{html.escape(row['Model'])}{' <span class=\"pill-tag\">Top Baseline</span>' if i == 0 else ''}</th>"
            f"<td class='num'>{row['CV_Accuracy']*100:.2f}%</td>"
            f"<td class='num'><strong>{acc_pct:.2f}%</strong></td>"
            f"<td class='num'>{row['Test_Precision']*100:.2f}%</td>"
            f"<td class='num'>{row['Test_Recall']*100:.2f}%</td>"
            f"<td class='num'>{row['Test_F1']*100:.2f}%</td>"
            f"<td class='num'>{row['Test_ROC_AUC']:.4f}</td>"
            "</tr>"
        )

    real_corpus_pills = "".join(
        f"<li class='corpus-pill real'><span>{html.escape(item['term'])}</span><span class='num'>{item['chi2']:.1f}</span></li>"
        for item in fs["top_real_features"][:10]
    )
    fake_corpus_pills = "".join(
        f"<li class='corpus-pill fake'><span>{html.escape(item['term'])}</span><span class='num'>{item['chi2']:.1f}</span></li>"
        for item in fs["top_fake_features"][:10]
    )

    figure_cards = "".join(
        "<figure class='chart-card'>"
        f"<img src='/figures/{html.escape(fname)}' alt='{html.escape(caption)}' loading='lazy'>"
        f"<figcaption>{html.escape(caption)}</figcaption>"
        "</figure>"
        for fname, caption in ALLOWED_FIGURES.items()
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Veritas Desk — Fake News ML &amp; Live 2026 Verification by Aj</title>
  <style>
    :root {{
      color-scheme: light dark;
      --paper: #f6f3ec;
      --paper-elevated: #ffffff;
      --paper-muted: #ede8dc;
      --ink: #14181f;
      --ink-muted: #4b5260;
      --rule: #d4cdbd;
      --rule-strong: #1f2937;
      --real: #0f6b4e;
      --real-soft: #e7f6ef;
      --fake: #b42318;
      --fake-soft: #fef0ee;
      --warn: #9a5306;
      --warn-soft: #fef6e6;
      --accent: #1e3a8a;
      --focus: #0b57d0;
      --shadow: 0 12px 32px -12px rgba(20, 24, 31, 0.14);
      --font-serif: Georgia, "Iowan Old Style", "Palatino Linotype", "Book Antiqua", serif;
      --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      --font-mono: ui-monospace, "Cascadia Mono", Consolas, monospace;
    }}

    @media (prefers-color-scheme: dark) {{
      :root {{
        --paper: #0f1218;
        --paper-elevated: #171c26;
        --paper-muted: #1e2431;
        --ink: #ede9df;
        --ink-muted: #a6adbb;
        --rule: #2c3444;
        --rule-strong: #d4cdbd;
        --real: #34d399;
        --real-soft: #0f2922;
        --fake: #f87171;
        --fake-soft: #311518;
        --warn: #fbbf24;
        --warn-soft: #2c220f;
        --accent: #93c5fd;
        --focus: #60a5fa;
        --shadow: 0 14px 36px -12px rgba(0, 0, 0, 0.55);
      }}
    }}

    * {{ box-sizing: border-box; }}

    body {{
      margin: 0;
      background: var(--paper);
      color: var(--ink);
      font-family: var(--font-sans);
      line-height: 1.55;
      text-align: start;
    }}

    .num {{
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }}

    .visually-hidden:where(:not(:focus-within, :active)) {{
      position: absolute !important;
      clip-path: inset(50%) !important;
      overflow: hidden !important;
      width: 1px !important;
      height: 1px !important;
      margin: -1px !important;
      padding: 0 !important;
      border: 0 !important;
      white-space: nowrap !important;
    }}

    .skip-link {{
      position: absolute;
      inset-inline-start: -9999px;
      inset-block-start: 0.75rem;
      background: var(--ink);
      color: var(--paper);
      padding: 0.65rem 1rem;
      border-radius: 0.35rem;
      font-weight: 700;
      text-decoration: none;
      z-index: 50;
    }}
    .skip-link:focus {{ inset-inline-start: 0.75rem; }}

    :is(a, button, input, textarea, [tabindex]):focus-visible {{
      outline: 3px solid var(--focus);
      outline-offset: 2px;
    }}

    .shell {{
      max-width: 1220px;
      margin-inline: auto;
      padding-inline: clamp(1rem, 2.5vw, 2.25rem);
    }}

    .masthead {{
      border-bottom: 3px double var(--rule-strong);
      padding-block: 1.15rem 1.35rem;
      background: var(--paper);
    }}

    .edition-bar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      padding-bottom: 0.75rem;
      margin-bottom: 0.9rem;
      border-bottom: 1px solid var(--rule);
      font-family: var(--font-mono);
      font-size: 0.78rem;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--ink-muted);
    }}

    .masthead-main {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 1.25rem;
    }}

    .masthead h1 {{
      margin: 0;
      font-family: var(--font-serif);
      font-size: clamp(2rem, 1.3rem + 2.4vw, 3.1rem);
      line-height: 1.08;
      letter-spacing: -0.02em;
      text-wrap: balance;
    }}

    .masthead-sub {{
      margin: 0.45rem 0 0;
      color: var(--ink-muted);
      font-size: 1rem;
      max-width: 64ch;
      text-wrap: pretty;
    }}

    .kpi-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
    }}

    .kpi-chip {{
      background: var(--paper-elevated);
      border: 1px solid var(--rule);
      border-radius: 0.45rem;
      padding: 0.5rem 0.85rem;
      min-inline-size: 110px;
    }}

    .kpi-chip .k-lbl {{
      display: block;
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-muted);
      font-weight: 600;
    }}

    .kpi-chip .k-val {{
      display: block;
      font-family: var(--font-mono);
      font-size: 1.12rem;
      font-weight: 700;
    }}

    main {{
      padding-block: 1.75rem 3.5rem;
      display: grid;
      gap: 2rem;
    }}

    .desk-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 1.5rem;
      align-items: start;
    }}

    @media (min-width: 960px) {{
      .desk-grid {{
        grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
      }}
    }}

    .panel {{
      background: var(--paper-elevated);
      border: 1px solid var(--rule);
      border-radius: 0.65rem;
      padding: clamp(1.15rem, 2vw, 1.65rem);
      box-shadow: var(--shadow);
    }}

    .section-eyebrow {{
      font-family: var(--font-mono);
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--ink-muted);
      margin: 0 0 0.3rem;
    }}

    h2 {{
      margin: 0 0 0.95rem;
      font-family: var(--font-serif);
      font-size: clamp(1.25rem, 1.05rem + 0.8vw, 1.6rem);
      line-height: 1.22;
      text-wrap: balance;
    }}

    h3 {{
      margin: 0 0 0.55rem;
      font-size: 0.95rem;
      font-weight: 700;
    }}

    .preset-row {{
      display: flex;
      flex-wrap: wrap;
      flex-wrap: balance;
      gap: 0.45rem;
      margin-bottom: 1.15rem;
    }}

    .preset-btn {{
      font: inherit;
      font-size: 0.84rem;
      font-weight: 600;
      min-block-size: 38px;
      padding: 0.35rem 0.75rem;
      border-radius: 999px;
      border: 1px solid var(--rule);
      background: var(--paper-muted);
      color: var(--ink);
      cursor: pointer;
    }}
    .preset-btn:hover {{ border-color: var(--ink); }}

    .field {{
      display: flex;
      flex-direction: column;
      gap: 0.3rem;
      margin-block-end: 1.05rem;
    }}

    .field-header {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 0.5rem;
    }}

    label {{
      font-weight: 700;
      font-size: 0.94rem;
    }}

    .hint {{
      font-size: 0.84rem;
      color: var(--ink-muted);
    }}

    input[type="text"], textarea {{
      width: 100%;
      font: inherit;
      font-size: max(1rem, 1em);
      padding: 0.72rem 0.85rem;
      border: 1.5px solid var(--rule);
      border-radius: 0.45rem;
      background: var(--paper-elevated);
      color: var(--ink);
    }}
    input[type="text"]:hover, textarea:hover {{ border-color: var(--ink-muted); }}

    textarea {{
      min-block-size: 195px;
      resize: vertical;
      line-height: 1.6;
    }}

    .checkbox-row {{
      display: flex;
      align-items: center;
      gap: 0.55rem;
      margin-block-end: 1.1rem;
      padding: 0.6rem 0.8rem;
      border-radius: 0.45rem;
      background: var(--paper);
      border: 1px solid var(--rule);
    }}
    .checkbox-row input[type="checkbox"] {{
      inline-size: 1.15rem;
      block-size: 1.15rem;
      accent-color: var(--real);
      cursor: pointer;
    }}
    .checkbox-row label {{
      font-weight: 600;
      font-size: 0.9rem;
      cursor: pointer;
    }}

    :is(input[type="text"], textarea):user-invalid,
    .user-invalid {{
      border-color: var(--fake);
      background: var(--fake-soft);
    }}

    .error-msg {{
      display: none;
      color: var(--fake);
      font-size: 0.86rem;
      font-weight: 600;
    }}
    .error-msg.visible {{ display: block; }}

    .form-footer {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
    }}

    .actions {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.6rem;
    }}

    .btn-primary {{
      font: inherit;
      font-weight: 700;
      min-block-size: 46px;
      padding: 0.65rem 1.35rem;
      border: 1.5px solid var(--ink);
      border-radius: 0.45rem;
      background: var(--ink);
      color: var(--paper);
      cursor: pointer;
    }}
    .btn-primary:hover {{ opacity: 0.9; }}
    .btn-primary:disabled {{ opacity: 0.55; cursor: wait; }}

    .btn-ghost {{
      font: inherit;
      font-weight: 600;
      min-block-size: 46px;
      padding: 0.65rem 1rem;
      border: 1.5px solid var(--rule);
      border-radius: 0.45rem;
      background: transparent;
      color: var(--ink);
      cursor: pointer;
    }}
    .btn-ghost:hover {{ background: var(--paper-muted); }}

    .scope-note {{
      font-size: 0.82rem;
      color: var(--ink-muted);
      font-family: var(--font-mono);
    }}

    .dossier-empty {{
      border: 1.5px dashed var(--rule);
      border-radius: 0.55rem;
      padding: 1.35rem;
      background: var(--paper);
    }}

    .pipeline-steps {{
      margin: 0.85rem 0 0;
      padding: 0;
      list-style: none;
      display: grid;
      gap: 0.55rem;
    }}

    .pipeline-steps li {{
      display: flex;
      gap: 0.65rem;
      align-items: baseline;
      font-size: 0.9rem;
    }}

    .step-num {{
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-weight: 700;
      padding: 0.1rem 0.4rem;
      border-radius: 0.25rem;
      background: var(--paper-muted);
      border: 1px solid var(--rule);
    }}

    .verdict-card {{
      display: none;
      gap: 1rem;
    }}
    .verdict-card.visible {{ display: grid; }}

    .verdict-banner {{
      border-radius: 0.55rem;
      padding: 1rem 1.15rem;
      border: 1.5px solid var(--rule);
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      flex-wrap: wrap;
      gap: 0.75rem;
    }}

    .verdict-banner.real {{
      background: var(--real-soft);
      border-color: var(--real);
    }}
    .verdict-banner.fake {{
      background: var(--fake-soft);
      border-color: var(--fake);
    }}
    .verdict-banner.uncertain {{
      background: var(--warn-soft);
      border-color: var(--warn);
    }}

    .verdict-stamp {{
      font-family: var(--font-serif);
      font-size: 1.48rem;
      font-weight: 700;
      line-height: 1.15;
    }}
    .verdict-banner.real .verdict-stamp {{ color: var(--real); }}
    .verdict-banner.fake .verdict-stamp {{ color: var(--fake); }}
    .verdict-banner.uncertain .verdict-stamp {{ color: var(--warn); }}

    .verdict-reason {{
      margin: 0.4rem 0 0;
      font-size: 0.9rem;
    }}

    .confidence-tier {{
      font-family: var(--font-mono);
      font-size: 0.76rem;
      font-weight: 700;
      text-transform: uppercase;
      padding: 0.25rem 0.6rem;
      border-radius: 0.3rem;
      border: 1px solid currentColor;
    }}

    .meter-block {{
      display: grid;
      gap: 0.4rem;
    }}

    .meter-track {{
      height: 12px;
      border-radius: 999px;
      background: var(--paper-muted);
      overflow: hidden;
      display: flex;
      border: 1px solid var(--rule);
    }}
    .meter-real {{ background: var(--real); transition: width 260ms ease; }}
    .meter-fake {{ background: var(--fake); transition: width 260ms ease; }}

    .meter-readout {{
      display: flex;
      justify-content: space-between;
      font-family: var(--font-mono);
      font-size: 0.86rem;
      font-weight: 700;
    }}

    .evidence-box {{
      border: 1px solid var(--rule);
      border-radius: 0.55rem;
      padding: 0.85rem 1rem;
      background: var(--paper);
      display: grid;
      gap: 0.55rem;
    }}

    .evidence-list {{
      margin: 0;
      padding: 0;
      list-style: none;
      display: grid;
      gap: 0.45rem;
    }}

    .evidence-item {{
      padding: 0.45rem 0.6rem;
      border-radius: 0.4rem;
      background: var(--paper-elevated);
      border: 1px solid var(--rule);
      font-size: 0.85rem;
    }}
    .evidence-item a {{
      color: var(--ink);
      font-weight: 600;
      text-decoration: underline;
      text-underline-offset: 2px;
    }}
    .evidence-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin-top: 0.2rem;
      font-size: 0.77rem;
      color: var(--ink-muted);
      font-family: var(--font-mono);
    }}

    .signals-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 0.9rem;
    }}

    .signal-list {{
      margin: 0;
      padding: 0;
      list-style: none;
      display: grid;
      gap: 0.35rem;
    }}

    .signal-item {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.84rem;
      padding: 0.3rem 0.55rem;
      border-radius: 0.35rem;
      background: var(--paper);
      border: 1px solid var(--rule);
    }}
    .signal-item.real {{ border-inline-start: 3px solid var(--real); }}
    .signal-item.fake {{ border-inline-start: 3px solid var(--fake); }}

    .history-wrap {{
      margin-top: 1.15rem;
      padding-top: 1rem;
      border-top: 1px solid var(--rule);
      display: none;
    }}
    .history-wrap.visible {{ display: block; }}

    .history-list {{
      margin: 0.45rem 0 0;
      padding: 0;
      list-style: none;
      display: grid;
      gap: 0.4rem;
    }}

    .history-btn {{
      width: 100%;
      text-align: start;
      font: inherit;
      font-size: 0.84rem;
      padding: 0.45rem 0.65rem;
      border-radius: 0.4rem;
      border: 1px solid var(--rule);
      background: var(--paper);
      color: var(--ink);
      display: flex;
      justify-content: space-between;
      gap: 0.75rem;
      cursor: pointer;
    }}
    .history-btn:hover {{ background: var(--paper-muted); }}

    .tab-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      border-bottom: 1px solid var(--rule);
      padding-bottom: 0.75rem;
      margin-bottom: 1.25rem;
    }}

    .tab-btn {{
      font: inherit;
      font-size: 0.92rem;
      font-weight: 700;
      min-block-size: 42px;
      padding: 0.45rem 1rem;
      border-radius: 0.45rem;
      border: 1px solid var(--rule);
      background: var(--paper);
      color: var(--ink-muted);
      cursor: pointer;
    }}
    .tab-btn[aria-selected="true"] {{
      background: var(--ink);
      color: var(--paper);
      border-color: var(--ink);
    }}
    .tab-panel[hidden] {{ display: none; }}

    .table-scroll {{ overflow-x: auto; }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.92rem;
    }}
    caption {{
      text-align: start;
      color: var(--ink-muted);
      font-size: 0.88rem;
      margin-bottom: 0.65rem;
    }}
    th, td {{
      padding: 0.65rem 0.75rem;
      border-bottom: 1px solid var(--rule);
      text-align: start;
    }}
    thead th {{
      font-family: var(--font-mono);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--ink-muted);
      border-bottom: 2px solid var(--rule-strong);
    }}

    .pill-tag {{
      display: inline-block;
      margin-inline-start: 0.4rem;
      font-family: var(--font-mono);
      font-size: 0.72rem;
      padding: 0.1rem 0.4rem;
      border-radius: 0.25rem;
      background: var(--real-soft);
      color: var(--real);
      border: 1px solid var(--real);
    }}

    .corpus-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 1.25rem;
    }}
    .corpus-list {{
      margin: 0.5rem 0 0;
      padding: 0;
      list-style: none;
      display: grid;
      gap: 0.4rem;
    }}
    .corpus-pill {{
      display: flex;
      justify-content: space-between;
      padding: 0.42rem 0.7rem;
      border-radius: 0.4rem;
      background: var(--paper);
      border: 1px solid var(--rule);
      font-size: 0.9rem;
    }}
    .corpus-pill.real {{ border-inline-start: 4px solid var(--real); }}
    .corpus-pill.fake {{ border-inline-start: 4px solid var(--fake); }}

    .charts-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 1.15rem;
    }}
    .chart-card {{
      margin: 0;
      background: #ffffff;
      color: #14181f;
      border: 1px solid var(--rule);
      border-radius: 0.55rem;
      padding: 0.75rem;
      display: grid;
      gap: 0.55rem;
    }}
    .chart-card img {{
      display: block;
      inline-size: 100%;
      block-size: auto;
      border-radius: 0.3rem;
    }}
    .chart-card figcaption {{
      font-size: 0.84rem;
      color: #4b5260;
      font-weight: 600;
    }}

    footer {{
      border-top: 1px solid var(--rule);
      padding-block: 1.25rem 2.25rem;
      font-size: 0.86rem;
      color: var(--ink-muted);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 0.75rem;
    }}

    @media (forced-colors: active) {{
      .panel, .kpi-chip, .verdict-banner, .signal-item, .corpus-pill, .evidence-box {{
        border: 1px solid CanvasText;
      }}
      .btn-primary {{ border: 2px solid ButtonText; }}
    }}
  </style>
</head>
<body>
  <a href="#main-content" class="skip-link">Skip to verification desk</a>

  <header class="masthead">
    <div class="shell">
      <div class="edition-bar">
        <span>VERITAS DESK &middot; HYBRID ML + LIVE 2026 NEWS CORROBORATION</span>
        <span>CORPUS: {ds['clean_rows']:,} UNIQUE ARTICLES &middot; AUTHOR: AJ</span>
      </div>
      <div class="masthead-main">
        <div>
          <h1>Fake News Verification Desk</h1>
          <p class="masthead-sub">
            Evaluates news claims across two layers: our calibrated Linear SVM linguistic classifier
            plus live news &amp; fact-check corroboration covering reporting up to the present year (2026).
          </p>
        </div>
        <div class="kpi-strip" aria-label="Verified Unseen Test Metrics">
          <div class="kpi-chip">
            <span class="k-lbl">ML Accuracy</span>
            <span class="k-val">{tuned['accuracy']*100:.2f}%</span>
          </div>
          <div class="kpi-chip">
            <span class="k-lbl">ML F1-Score</span>
            <span class="k-val">{tuned['f1']*100:.2f}%</span>
          </div>
          <div class="kpi-chip">
            <span class="k-lbl">ML ROC-AUC</span>
            <span class="k-val">{tuned['roc_auc']:.4f}</span>
          </div>
          <div class="kpi-chip">
            <span class="k-lbl">Live Coverage</span>
            <span class="k-val">Up to 2026</span>
          </div>
        </div>
      </div>
    </div>
  </header>

  <main id="main-content" tabindex="-1" class="shell">
    <div class="desk-grid">
      <section class="panel" aria-labelledby="submit-heading">
        <p class="section-eyebrow">01 / Specimen Input</p>
        <h2 id="submit-heading">Submit Article Copy for Triage</h2>

        <div class="preset-row" aria-label="Load test scenarios">
          <button type="button" class="preset-btn" data-preset="fed2026">Sample: Fed Dec 2026 News</button>
          <button type="button" class="preset-btn" data-preset="political">Sample: US Political Wire</button>
          <button type="button" class="preset-btn" data-preset="fake">Sample: Conspiracy Clickbait</button>
          <button type="button" class="preset-btn" data-preset="science">Sample: Science Report</button>
        </div>

        <form id="predict-form" aria-labelledby="submit-heading" novalidate>
          <div class="field">
            <label for="news-title">Headline <span class="hint">(optional, boosts live search accuracy)</span></label>
            <input type="text" id="news-title" name="title" placeholder="e.g., Federal Reserve raises interest rates by a quarter point in December 2026">
          </div>

          <div class="field">
            <div class="field-header">
              <label for="news-text">Article Body or Claim Text <span aria-hidden="true">*</span></label>
              <span id="word-counter" class="scope-note">0 words</span>
            </div>
            <span id="text-hint" class="hint">
              Returns REAL, FAKE, or UNCERTAIN (neither confirmed nor debunked).
            </span>
            <textarea id="news-text" name="text" required minlength="10" aria-describedby="text-hint" data-error="text-error" placeholder="Paste any news headline, recent 2026 event, or full article copy..."></textarea>
            <div id="text-error" class="error-msg">
              <span role="img" aria-label="Error">!</span> Enter at least 10 characters of news text before running analysis.
            </div>
          </div>

          <div class="checkbox-row">
            <input type="checkbox" id="verify-live" name="verify_live" checked>
            <label for="verify-live">Corroborate against live news sources up to 2026 (Google News RSS)</label>
          </div>

          <div class="form-footer">
            <div class="actions">
              <button type="submit" id="submit-btn" class="btn-primary">Run Hybrid Verification</button>
              <button type="reset" class="btn-ghost">Reset Desk</button>
            </div>
            <span class="scope-note">ML + Live Evidence Fusion</span>
          </div>
        </form>
      </section>

      <aside class="panel" aria-labelledby="verdict-heading">
        <p class="section-eyebrow">02 / Forensic Verdict</p>
        <h2 id="verdict-heading">Verdict, Live Sources &amp; ML Signals</h2>

        <div id="live-announcer" class="visually-hidden" aria-live="polite"></div>

        <div id="dossier-empty" class="dossier-empty">
          <h3>Awaiting Article Specimen</h3>
          <p class="hint" style="margin: 0;">
            Submit copy on the left or pick a preset scenario to verify claims against both
            linguistic ML weights and live news reporting up to December 2026.
          </p>
          <ol class="pipeline-steps">
            <li><span class="step-num">01</span><span>NLTK normalization + TF-IDF &amp; Chi-Squared Calibrated Linear SVM</span></li>
            <li><span class="step-num">02</span><span>Live entity/keyword query across dated news outlets up to 2026</span></li>
            <li><span class="step-num">03</span><span>3-way fusion verdict: REAL, FAKE, or UNCERTAIN (neither confirmed nor debunked)</span></li>
          </ol>
        </div>

        <div id="verdict-card" class="verdict-card" role="region" aria-label="Prediction Verdict">
          <div id="verdict-banner" class="verdict-banner">
            <div>
              <div id="verdict-stamp" class="verdict-stamp"></div>
              <p id="verdict-reason" class="verdict-reason"></p>
              <div id="verdict-meta" class="hint" style="margin-top: 0.25rem;"></div>
            </div>
            <span id="confidence-tier" class="confidence-tier"></span>
          </div>

          <div class="meter-block">
            <div class="meter-readout">
              <span id="label-real">ML Style REAL: 50.0%</span>
              <span id="label-fake">ML Style FAKE: 50.0%</span>
            </div>
            <div class="meter-track" aria-hidden="true">
              <div id="meter-real" class="meter-real" style="width: 50%;"></div>
              <div id="meter-fake" class="meter-fake" style="width: 50%;"></div>
            </div>
          </div>

          <div id="evidence-box" class="evidence-box">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
              <h3 style="margin:0;">Live News Corroboration (Through 2026)</h3>
              <span id="evidence-summary" class="scope-note"></span>
            </div>
            <ul id="evidence-list" class="evidence-list"></ul>
          </div>

          <div class="signals-grid">
            <div>
              <h3>Matched ML REAL Signals</h3>
              <ul id="real-signals" class="signal-list"></ul>
            </div>
            <div>
              <h3>Matched ML FAKE Signals</h3>
              <ul id="fake-signals" class="signal-list"></ul>
            </div>
          </div>
        </div>

        <div id="history-wrap" class="history-wrap">
          <h3>Recent Session Checks</h3>
          <ul id="history-list" class="history-list"></ul>
        </div>
      </aside>
    </div>

    <section class="panel" aria-labelledby="analytics-heading">
      <p class="section-eyebrow">03 / Evaluation Dossier</p>
      <h2 id="analytics-heading">Model Benchmarks, Top Corpus Signals &amp; Diagnostic Plots</h2>

      <div class="tab-bar" role="tablist" aria-label="Analytics sections">
        <button type="button" class="tab-btn" role="tab" id="tab-bench" aria-selected="true" aria-controls="panel-bench">Model Benchmarks</button>
        <button type="button" class="tab-btn" role="tab" id="tab-signals" aria-selected="false" aria-controls="panel-signals">Top Chi-Squared Terms</button>
        <button type="button" class="tab-btn" role="tab" id="tab-charts" aria-selected="false" aria-controls="panel-charts">Diagnostic Charts</button>
      </div>

      <div id="panel-bench" class="tab-panel" role="tabpanel" aria-labelledby="tab-bench">
        <div class="table-scroll">
          <table>
            <caption>5-Fold Stratified Cross-Validation (4,875 train articles) and Unseen Test Evaluation (1,219 test articles). Tuned Calibrated Linear SVM reaches 94.67% accuracy and 94.74% F1.</caption>
            <thead>
              <tr>
                <th scope="col">Classifier</th>
                <th scope="col">CV Acc</th>
                <th scope="col">Test Acc</th>
                <th scope="col">Precision</th>
                <th scope="col">Recall</th>
                <th scope="col">F1-Score</th>
                <th scope="col">ROC-AUC</th>
              </tr>
            </thead>
            <tbody>
              {"".join(model_rows)}
            </tbody>
          </table>
        </div>
      </div>

      <div id="panel-signals" class="tab-panel" role="tabpanel" aria-labelledby="tab-signals" hidden>
        <p class="hint" style="margin-top: 0;">
          Highest-scoring n-grams from univariate Chi-Squared (<span class="num">chi2</span>) selection across the training corpus ({fs['full_tfidf_vocab_size']:,} raw vocabulary terms). Live news corroboration bridges events beyond the 2016 training window up to 2026.
        </p>
        <div class="corpus-grid">
          <div>
            <h3>Top Predictive Terms &mdash; REAL</h3>
            <ul class="corpus-list">{real_corpus_pills}</ul>
          </div>
          <div>
            <h3>Top Predictive Terms &mdash; FAKE</h3>
            <ul class="corpus-list">{fake_corpus_pills}</ul>
          </div>
        </div>
      </div>

      <div id="panel-charts" class="tab-panel" role="tabpanel" aria-labelledby="tab-charts" hidden>
        <div class="charts-grid">
          {figure_cards}
        </div>
      </div>
    </section>
  </main>

  <footer class="shell">
    <span>Fake News Detection Project &middot; Author: Aj</span>
    <span>Hybrid verification combines static ML style features with live Google News RSS coverage through 2026.</span>
  </footer>

  <script>
    const PRESETS = {{
      fed2026: {{
        title: 'Federal Reserve raises interest rates by a quarter point in December 2026',
        text: 'Federal Reserve raises interest rates by a quarter point in December 2026 amid inflation concerns, marking a policy shift at its final meeting of the year.'
      }},
      political: {{
        title: 'Senate leaders open debate on bipartisan infrastructure package',
        text: 'WASHINGTON — Senate lawmakers debated a bipartisan infrastructure and budget bill on Tuesday, with Republican and Democratic leaders trading proposals over federal spending caps ahead of next week’s committee vote.'
      }},
      fake: {{
        title: 'BREAKING SHOCKING TRUTH: Underground bankers hiding cure for every disease',
        text: 'BREAKING SHOCKING TRUTH: Secret underground bankers caught hiding cure for every disease while mainstream media lies to cover up massive global conspiracy! Share before they delete this!'
      }},
      science: {{
        title: 'European Space Agency satellite calibration maneuver',
        text: 'Scientists at the European Space Agency confirmed that the satellite completed its orbital calibration maneuver on Tuesday and began transmitting atmospheric telemetry data to ground stations.'
      }}
    }};

    const form = document.getElementById('predict-form');
    const titleInput = document.getElementById('news-title');
    const textInput = document.getElementById('news-text');
    const verifyLiveInput = document.getElementById('verify-live');
    const textError = document.getElementById('text-error');
    const wordCounter = document.getElementById('word-counter');
    const submitBtn = document.getElementById('submit-btn');
    const dossierEmpty = document.getElementById('dossier-empty');
    const verdictCard = document.getElementById('verdict-card');
    const verdictBanner = document.getElementById('verdict-banner');
    const verdictStamp = document.getElementById('verdict-stamp');
    const verdictReason = document.getElementById('verdict-reason');
    const verdictMeta = document.getElementById('verdict-meta');
    const confidenceTier = document.getElementById('confidence-tier');
    const labelReal = document.getElementById('label-real');
    const labelFake = document.getElementById('label-fake');
    const meterReal = document.getElementById('meter-real');
    const meterFake = document.getElementById('meter-fake');
    const evidenceBox = document.getElementById('evidence-box');
    const evidenceSummary = document.getElementById('evidence-summary');
    const evidenceList = document.getElementById('evidence-list');
    const realSignalsEl = document.getElementById('real-signals');
    const fakeSignalsEl = document.getElementById('fake-signals');
    const historyWrap = document.getElementById('history-wrap');
    const historyList = document.getElementById('history-list');
    const announcer = document.getElementById('live-announcer');

    const sessionHistory = [];

    const updateWordCount = () => {{
      const words = textInput.value.trim() ? textInput.value.trim().split(/\\s+/).length : 0;
      wordCounter.textContent = `${{words}} word${{words === 1 ? '' : 's'}}`;
    }};

    const syncValidation = (show) => {{
      const valid = textInput.value.trim().length >= 10;
      if (show && !valid) {{
        textInput.classList.add('user-invalid');
        textInput.setAttribute('aria-invalid', 'true');
        textInput.setAttribute('aria-describedby', 'text-hint text-error');
        textError.classList.add('visible');
      }} else {{
        textInput.classList.remove('user-invalid');
        textInput.setAttribute('aria-invalid', 'false');
        textInput.setAttribute('aria-describedby', 'text-hint');
        textError.classList.remove('visible');
      }}
      return valid;
    }};

    textInput.setAttribute('aria-invalid', 'false');
    textInput.addEventListener('input', () => {{
      updateWordCount();
      if (textInput.getAttribute('aria-invalid') === 'true') syncValidation(true);
    }});
    textInput.addEventListener('blur', () => {{
      if (textInput.value.length > 0) syncValidation(true);
    }});

    document.querySelectorAll('.preset-btn').forEach((btn) => {{
      btn.addEventListener('click', () => {{
        const p = PRESETS[btn.dataset.preset];
        if (!p) return;
        titleInput.value = p.title;
        textInput.value = p.text;
        updateWordCount();
        syncValidation(false);
        form.requestSubmit();
      }});
    }});

    const renderSignalList = (el, items, cls) => {{
      el.innerHTML = '';
      if (!items.length) {{
        const li = document.createElement('li');
        li.className = 'hint';
        li.textContent = 'No strong matches in vocabulary.';
        el.appendChild(li);
        return;
      }}
      items.forEach((item) => {{
        const li = document.createElement('li');
        li.className = `signal-item ${{cls}}`;
        const termSpan = document.createElement('span');
        termSpan.textContent = item.term;
        const valSpan = document.createElement('span');
        valSpan.className = 'num';
        valSpan.textContent = `${{cls === 'fake' ? '+' : '-'}}${{item.weight.toFixed(3)}}`;
        li.append(termSpan, valSpan);
        el.appendChild(li);
      }});
    }};

    const renderEvidence = (ev) => {{
      evidenceList.innerHTML = '';
      if (!ev || ev.live_status === 'disabled') {{
        evidenceBox.style.display = 'none';
        return;
      }}
      evidenceBox.style.display = 'grid';

      if (ev.live_status !== 'ok') {{
        evidenceSummary.textContent = 'Live search unavailable';
        const li = document.createElement('li');
        li.className = 'hint';
        li.textContent = 'Could not reach live news feed; verdict relies on local ML classifier.';
        evidenceList.appendChild(li);
        return;
      }}

      evidenceSummary.textContent = `Query: "${{ev.query}}" · ${{ev.credible_corroborating_count}} credible / ${{ev.corroborating_count}} matching`;
      const articles = ev.articles || [];
      if (!articles.length) {{
        const li = document.createElement('li');
        li.className = 'hint';
        li.textContent = 'No matching reports found in live news coverage through 2026.';
        evidenceList.appendChild(li);
        return;
      }}

      articles.forEach((art) => {{
        const li = document.createElement('li');
        li.className = 'evidence-item';
        const a = document.createElement('a');
        a.href = art.link;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = art.title;

        const meta = document.createElement('div');
        meta.className = 'evidence-meta';
        const tag = art.is_debunk ? 'DEBUNK / FACT-CHECK' : (art.is_credible ? 'CREDIBLE OUTLET' : 'NEWS MATCH');
        meta.textContent = `${{tag}} · ${{art.source}} · ${{art.pub_date}}`;
        li.append(a, meta);
        evidenceList.appendChild(li);
      }});
    }};

    const renderResult = (data, titleVal, textVal, recordHistory = true) => {{
      const lbl = data.label;
      const pReal = data.confidence_real * 100;
      const pFake = data.confidence_fake * 100;
      const cls = lbl === 'REAL' ? 'real' : (lbl === 'FAKE' ? 'fake' : 'uncertain');

      dossierEmpty.style.display = 'none';
      verdictCard.classList.add('visible');
      verdictBanner.className = 'verdict-banner ' + cls;

      if (lbl === 'REAL') verdictStamp.textContent = '✓ LIKELY REAL NEWS';
      else if (lbl === 'FAKE') verdictStamp.textContent = '✕ LIKELY FAKE NEWS';
      else verdictStamp.textContent = '⚠ UNVERIFIED / NEITHER';

      verdictReason.textContent = data.verdict_reason || '';
      verdictMeta.textContent = `${{data.word_count}} words · ${{data.cleaned_token_count}} NLP tokens · ML style: ${{data.ml_label}}`;
      confidenceTier.textContent = lbl === 'UNCERTAIN' ? 'Needs Manual Check' : (Math.max(pReal, pFake) >= 85 || data.live_evidence?.credible_corroborating_count >= 2 ? 'High Confidence' : 'Moderate');

      labelReal.textContent = `ML Style REAL: ${{pReal.toFixed(1)}}%`;
      labelFake.textContent = `ML Style FAKE: ${{pFake.toFixed(1)}}%`;
      meterReal.style.width = `${{pReal.toFixed(1)}}%`;
      meterFake.style.width = `${{pFake.toFixed(1)}}%`;

      renderEvidence(data.live_evidence);
      renderSignalList(realSignalsEl, data.real_signals || [], 'real');
      renderSignalList(fakeSignalsEl, data.fake_signals || [], 'fake');
      announcer.textContent = `Verdict: ${{lbl}}. ${{data.verdict_reason || ''}}`;

      if (recordHistory) {{
        sessionHistory.unshift({{ title: titleVal, text: textVal, data }});
        if (sessionHistory.length > 4) sessionHistory.pop();
        historyWrap.classList.add('visible');
        historyList.innerHTML = '';
        sessionHistory.forEach((entry) => {{
          const li = document.createElement('li');
          const b = document.createElement('button');
          b.type = 'button';
          b.className = 'history-btn';
          const preview = (entry.title || entry.text).slice(0, 44) + '...';
          const left = document.createElement('span');
          left.textContent = preview;
          const right = document.createElement('strong');
          right.className = 'num';
          right.textContent = entry.data.label;
          b.append(left, right);
          b.addEventListener('click', () => {{
            titleInput.value = entry.title;
            textInput.value = entry.text;
            updateWordCount();
            renderResult(entry.data, entry.title, entry.text, false);
          }});
          li.appendChild(b);
          historyList.appendChild(li);
        }});
      }}
    }};

    form.addEventListener('reset', () => {{
      setTimeout(() => {{
        updateWordCount();
        syncValidation(false);
        verdictCard.classList.remove('visible');
        dossierEmpty.style.display = 'block';
        announcer.textContent = '';
      }});
    }});

    form.addEventListener('submit', async (e) => {{
      e.preventDefault();
      if (!syncValidation(true)) {{
        textInput.focus();
        announcer.textContent = 'Enter at least 10 characters of news text before running analysis.';
        return;
      }}

      submitBtn.disabled = true;
      submitBtn.textContent = verifyLiveInput.checked ? 'Checking ML + Live 2026 News...' : 'Analyzing ML...';

      try {{
        const resp = await fetch('/api/predict', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{
            title: titleInput.value.trim(),
            text: textInput.value.trim(),
            verify_live: verifyLiveInput.checked,
          }}),
        }});
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || 'Prediction failed');
        renderResult(data, titleInput.value.trim(), textInput.value.trim(), true);
      }} catch (err) {{
        dossierEmpty.style.display = 'none';
        verdictCard.classList.add('visible');
        verdictBanner.className = 'verdict-banner uncertain';
        verdictStamp.textContent = 'Request Error';
        verdictReason.textContent = err.message;
        announcer.textContent = 'Error: ' + err.message;
      }} finally {{
        submitBtn.disabled = false;
        submitBtn.textContent = 'Run Hybrid Verification';
      }}
    }});

    const tabs = [...document.querySelectorAll('[role="tab"]')];
    const panels = [...document.querySelectorAll('[role="tabpanel"]')];
    const activateTab = (tab) => {{
      tabs.forEach((t) => t.setAttribute('aria-selected', String(t === tab)));
      panels.forEach((p) => {{ p.hidden = p.id !== tab.getAttribute('aria-controls'); }});
    }};
    tabs.forEach((tab, idx) => {{
      tab.addEventListener('click', () => activateTab(tab));
      tab.addEventListener('keydown', (e) => {{
        if (e.key === 'ArrowRight') {{
          const next = tabs[(idx + 1) % tabs.length];
          next.focus();
          activateTab(next);
        }} else if (e.key === 'ArrowLeft') {{
          const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
          prev.focus();
          activateTab(prev);
        }}
      }});
    }});
  </script>
</body>
</html>
"""


HTML_PAGE = build_html_page().encode("utf-8")


class FakeNewsHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the editorial UI, charts, and hybrid /api/predict."""

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(HTML_PAGE)))
            self.end_headers()
            self.wfile.write(HTML_PAGE)
        elif self.path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "author": "Aj", "live_year_cap": 2026})
        elif self.path.startswith("/figures/"):
            fname = self.path.removeprefix("/figures/")
            if fname in ALLOWED_FIGURES and (FIGURES_DIR / fname).is_file():
                data = (FIGURES_DIR / fname).read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Figure not found"})
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            title = str(payload.get("title", "")).strip()
            text = str(payload.get("text", "")).strip()
            verify_live = bool(payload.get("verify_live", True))
            combined = f"{title} {text}".strip()

            if len(combined) < 10:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Please provide at least 10 characters of text."})
                return

            cleaned = PREPROCESSOR.clean_text(combined)
            pred = int(MODEL.predict([cleaned])[0])
            probs = MODEL.predict_proba([cleaned])[0]
            ml_label = "FAKE" if pred == 1 else "REAL"
            signals = explain_prediction(cleaned)

            if verify_live:
                live_ev = fetch_live_news_evidence(text=text, title=title)
                fused = fuse_verdict(float(probs[0]), float(probs[1]), len(combined.split()), live_ev)
                final_label = fused["final_label"]
                verdict_reason = fused["verdict_reason"]
            else:
                live_ev = {"live_status": "disabled", "articles": []}
                final_label = ml_label
                verdict_reason = "Live news corroboration disabled; showing ML linguistic prediction only."

            self._send_json(
                HTTPStatus.OK,
                {
                    "label": final_label,
                    "ml_label": ml_label,
                    "verdict_reason": verdict_reason,
                    "confidence_real": round(float(probs[0]), 4),
                    "confidence_fake": round(float(probs[1]), 4),
                    "word_count": len(combined.split()),
                    "cleaned_token_count": len(cleaned.split()),
                    "live_evidence": live_ev,
                    **signals,
                },
            )
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}", flush=True)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), FakeNewsHandler)
    print(f"Veritas Desk (ML + Live 2026) running at http://localhost:{PORT} (Press Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
