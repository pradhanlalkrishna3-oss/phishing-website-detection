# External Datasets (Optional for Retraining / Offline Evaluation)

Running the PhishShield-X dashboard, live URL scanner, SQLite history, and all 85 automated
pytest tests requires **only** `data/scan_history.db` (already included here).

Large public benchmark datasets (~1.94 GB) are intentionally omitted from this portable copy.
To re-run `training/` or `evaluation/` scripts locally, place them at:

- `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` — UCI ML Repository #967 (DOI: 10.17632/shwpxscxy2.1)
- `data/external/hannousse_2021.csv` — Mendeley Data (DOI: 10.17632/c2gw7fy2j4)
- `data/external/phreshphish/` — Hugging Face `phreshphish/phreshphish` v1.0.1 (CC-BY-4.0)
