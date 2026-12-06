import json, joblib, numpy as np
from itertools import combinations_with_replacement
ttr = joblib.load("model/best_model.pkl"); pipe = ttr.regressor_
ct = pipe.named_steps["prep"]; num = ct.named_transformers_["num"]; od = ct.named_transformers_["ord"]
ohe = ct.named_transformers_["nom"]; sc2 = pipe.named_steps["sc2"]; lin = pipe.named_steps["model"]
n_in = len(ct.get_feature_names_out()); idx = [[i] for i in range(n_in)] + [list(c) for c in combinations_with_replacement(range(n_in), 2)]
out = dict(
 num_cols=["area","bedrooms","bathrooms","age","floor"],
 num_median=num.named_steps["imp"].statistics_.tolist(), num_mean=num.named_steps["sc"].mean_.tolist(), num_scale=num.named_steps["sc"].scale_.tolist(),
 finishing=["Unfinished","Semi-finished","Fully-finished"], ord_mean=float(od.named_steps["sc"].mean_[0]), ord_scale=float(od.named_steps["sc"].scale_[0]),
 districts=ohe.categories_[0].tolist(), poly_idx=idx, sc2_mean=sc2.mean_.tolist(), sc2_scale=sc2.scale_.tolist(),
 coef=lin.coef_.tolist(), intercept=float(lin.intercept_), log_target=True)
json.dump(out, open("web/model.json","w"))
print("features:", n_in, "->", len(idx))
