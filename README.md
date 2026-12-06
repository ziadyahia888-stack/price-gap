# 🏠 Egypt Flat Price Predictor

Regression project built from the *Machine Learning Engineer* handbook (Mohamed Waleed): predict a flat's sale price in EGP.

**Techniques used (from the book):** Linear / Multiple / Polynomial / KNN regression · train-test split before fitting · median imputation · one-hot (nominal) + ordinal encoding · StandardScaler · Pipelines · MAE, RMSE, R² · overfitting check (train vs test R²) · 5-fold CV.

## Results (test set, 20 %)
| Model | Test R² | MAE % of price |
|---|---|---|
| **Polynomial (2) + log(price)** | **0.947** | **10.0 %** |
| Polynomial (2) | 0.946 | 10.6 % |
| Polynomial (3) | 0.937 | 11.0 % |
| Linear + log(price) | 0.912 | 12.6 % |
| Linear | 0.868 | 16.3 % |
| KNN (5) | 0.713 | 20.5 % |

Full table: `reports/results.csv`. KNN overfits (train R² = 1.0) and suffers from the many one-hot columns, exactly as the book predicts.

## Run
```bash
pip install -r requirements.txt
python make_dataset.py          # synthetic data (skip if you have a real CSV)
python train.py                 # or: python train.py path/to/real.csv
python export_model.py          # writes web/model.json for the site
```
Real data must have columns: `area, bedrooms, bathrooms, age, floor, finishing, district, price`.

## Deploy
Static site in `web/` (prediction runs in JS using the exported coefficients). `vercel.json` already points to it.

> ⚠️ The bundled dataset is **synthetic**. Swap in real listings for real-market accuracy.
