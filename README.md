# Fake News Detection using Machine Learning

**Author:** Aj  
**Project Files:**
- `Aj_Fake_News_Detection.py` — End-to-end reproducible Python ML pipeline
- `Aj_Fake_News_Detection.ipynb` — Executed Jupyter Notebook with inline visualizations and commentary
- `Aj_web_app.py` — Localhost web app ("Veritas Desk") serving interactive predictions, per-term attribution, and charts on `http://localhost:8000`
- `Aj_Fake_News_Detection_Report.pdf` — Comprehensive methodology, evaluation, and findings report
- `data/Aj_fake_or_real_news.csv` — Fake and Real News dataset (6,335 raw articles; 6,094 deduplicated unique articles)
- `models/Aj_best_fake_news_model.pkl` — Serialized best calibrated Linear SVM + TF-IDF + Chi-Squared pipeline
- `outputs/` — Model comparison CSV (`Aj_model_comparison.csv`) and complete metrics JSON (`Aj_metrics_summary.json`)
- `figures/` — Publication-ready diagnostic charts

## Setup & Execution

```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Run the complete ML pipeline
python Aj_Fake_News_Detection.py

# Launch the Veritas Desk web app locally
python Aj_web_app.py
```

## One-Click Cloud Deployment

Deploy **Veritas Desk** directly from GitHub (`render.yaml` & `Procfile` included):

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Arjun173/FakeNewsDetector)

Or deploy on Railway / any Python PaaS using `Procfile` (`web: python Aj_web_app.py`).

