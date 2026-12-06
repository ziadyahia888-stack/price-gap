import sys, json, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

path = sys.argv[1] if len(sys.argv) > 1 else "data/egypt_flats.csv"
df = pd.read_csv(path)
print(df.shape); print(df.isnull().sum()[lambda s: s > 0])
X, y = df.drop("price", axis=1), df["price"]
NUM = ["area", "bedrooms", "bathrooms", "age", "floor"]
ORD = ["finishing"]; NOM = ["district"]
FIN = ["Unfinished", "Semi-finished", "Fully-finished"]

# Part 20: split BEFORE anything that learns
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

def prep():   # Part 30: preprocessing lives inside the pipeline -> fitted on train only
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("ord", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OrdinalEncoder(categories=[FIN])), ("sc", StandardScaler())]), ORD),
        ("nom", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), NOM)])

def make(model, poly=None, logy=False):
    steps = [("prep", prep())]
    if poly: steps += [("poly", PolynomialFeatures(degree=poly, include_bias=False)), ("sc2", StandardScaler())]
    steps += [("model", model)]
    p = Pipeline(steps)
    return TransformedTargetRegressor(p, func=np.log, inverse_func=np.exp) if logy else p

models = {}
for logy in (False, True):
    t = " + log(price)" if logy else ""
    models[f"Linear{t}"] = make(LinearRegression(), logy=logy)
    for d in (2, 3): models[f"Polynomial ({d}){t}"] = make(LinearRegression(), poly=d, logy=logy)
    for k in (3, 5, 10, 15): models[f"KNN ({k}){t}"] = make(KNeighborsRegressor(n_neighbors=k, weights="distance"), logy=logy)

kf = KFold(5, shuffle=True, random_state=42); rows = []
for name, m in models.items():
    cv = cross_val_score(m, X_tr, y_tr, cv=kf, scoring="r2")
    m.fit(X_tr, y_tr); p = m.predict(X_te)
    rows.append(dict(Model=name, MAE=mean_absolute_error(y_te, p), RMSE=np.sqrt(mean_squared_error(y_te, p)),
                     MAE_pct=mean_absolute_error(y_te, p) / y_te.mean() * 100,
                     CV_R2=cv.mean(), Test_R2=r2_score(y_te, p), Train_R2=m.score(X_tr, y_tr)))
res = pd.DataFrame(rows).sort_values("Test_R2", ascending=False).round(4)
res.to_csv("reports/results.csv", index=False); print(res.to_string(index=False))

best_name = res.iloc[0]["Model"]; best = models[best_name]
p = best.predict(X_te)
print(f"\nBEST: {best_name}  R2={r2_score(y_te,p):.4f}  MAE={mean_absolute_error(y_te,p):,.0f} EGP")
joblib.dump(best, "model/best_model.pkl")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].barh(res["Model"][::-1], res["Test_R2"][::-1], color="#2563eb"); ax[0].set_xlim(res.Test_R2.min()-.02, 1)
ax[0].set_title("Test R² by model"); ax[1].scatter(y_te/1e6, p/1e6, s=6, alpha=.5)
lim = [0, y_te.max()/1e6]; ax[1].plot(lim, lim, "r--"); ax[1].set_xlabel("Actual (M EGP)"); ax[1].set_ylabel("Predicted (M EGP)")
ax[1].set_title(best_name); plt.tight_layout(); plt.savefig("reports/results.png", dpi=130)
