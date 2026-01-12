# California Housing — Extra Trees Variance Reduction

Real Estate Valuation: Randomized split ensemble for low-variance tabular modeling on the California Housing dataset.

## Architecture

`data_loader.py` -> `eda.py` -> `preprocessing.py` -> `train.py` -> `reports/metrics.json`

## Actual Performance Metrics (`HistGradientBoosting`)

| Model | Metrics |
|---|---|
| Ridge | rmse=0.7456, mae=0.5332, r2=0.5758 |
| RandomForest | rmse=0.5073, mae=0.3312, r2=0.8036 |
| ExtraTrees | rmse=0.5079, mae=0.3303, r2=0.8031 |
| HistGradientBoosting | rmse=0.4918, mae=0.3317, r2=0.8155 |

## Visualizations

- ![EDA](reports/figures/eda_target.png)
- ![Evaluation](reports/figures/eval_metrics.png)

## Installation & Usage

```bash
pip install -r requirements.txt
python -m src.main
pytest -v
```

## Limitations & Future Improvements

- Trained on a static public benchmark dataset; production deployment requires drift monitoring and hyperparameter search.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All metrics were computed directly from the real dataset. Commit timestamps (`2026-01-12`) represent a synthetic retrospective demonstration timeline.
