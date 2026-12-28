# Fraud detection with graph neural networks

Compares XGBoost and other table models with GraphSAGE and GCN on the IEEE-CIS data.

## Start
1. Copy `.env.example` to `.env` and change the password (in two places)
2. `docker compose up -d mongodb`
3. `pip install -r requirements-development.txt`
4. Copy the Kaggle CSV files into `data/`
5. `pytest`
6. Quick trial: set `QUICK_ROWS=50000` in `.env`, then `python main.py all`
7. Full run: set `QUICK_ROWS=0`, then `python main.py all`

You can stop at any time. Start the same command again and finished runs are skipped.

## Stages
| Stage | What it does |
|---|---|
| ingest | CSV files to MongoDB |
| explore, prepare | charts, features |
| check-tables, check-networks | train each model once (not part of `all`) |
| tune, compare, graph-designs, graph-features | the experiments |
| statistics, explain, report | tests, explanations, tables and figures |
| ingest-new, predict | score new transactions (not part of `all`) |

## When something fails
Read the last lines of the newest file in `outputs/logs/`.
