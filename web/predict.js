function predictPrice(M, f) {            // f: {area,bedrooms,bathrooms,age,floor,finishing,district}
  const x = [];
  M.num_cols.forEach((c, i) => {
    let v = (f[c] === null || f[c] === undefined || f[c] === "" || Number.isNaN(f[c])) ? M.num_median[i] : Number(f[c]);
    x.push((v - M.num_mean[i]) / M.num_scale[i]);
  });
  x.push((M.finishing.indexOf(f.finishing) - M.ord_mean) / M.ord_scale);
  M.districts.slice(1).forEach(d => x.push(f.district === d ? 1 : 0));   // one-hot, drop_first
  let y = M.intercept;
  M.poly_idx.forEach((ix, k) => {
    const v = ix.reduce((a, i) => a * x[i], 1);
    y += ((v - M.sc2_mean[k]) / M.sc2_scale[k]) * M.coef[k];
  });
  return M.log_target ? Math.exp(y) : y;
}
if (typeof module !== "undefined") module.exports = { predictPrice };
