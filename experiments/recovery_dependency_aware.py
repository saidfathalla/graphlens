#!/usr/bin/env python3
"""Dependency-aware baselines and robustness of the value recovery (Module 1).

Part A repeats the masking experiment of recovery_masking.py (same masks, rates and
repeats) with baselines that also use the declared dependency y = x2/x1:
  - MICE on log x1, log x2 and log y, where the dependency is linear
    (log x2 = log y + log x1), back-transformed and rounded to whole counts;
  - k-NN or MICE followed by projection onto the dependency: a hidden count is set to
    round(y * x1) and a hidden ratio to x2 / x1 wherever the other two values are
    observed; where both are hidden, the imputed count is kept and the ratio derived
    from it.

Part B perturbs the observed values before masking 30% of the counts or ratios, and
compares every method with the true values:
  - ratio rounded to 3 or 2 decimals (published: 4);
  - multiplicative noise of 1% or 5% on the ratio (re-rounded to 4 decimals) or on x1
    (re-rounded to a whole count);
  - 5% of the fully observed rows made inconsistent (count changed, ratio kept), to
    measure how many such rows are flagged.

  python3 experiments/recovery_dependency_aware.py -q queries/eventskg-query.rq \
      -f data/eventskg.ttl -p profiles/eventskg-profile.yaml -o results/recovery_dependency
"""
import argparse
import logging
import os
import sys
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recovery_masking import SCENARIOS, load  # noqa: E402

warnings.filterwarnings("ignore")
TOL = {"x2": 0.5, "y": 0.0005}       # same exactness thresholds as recovery_masking.py


def impute(name, masked, x1, x2, y, seed):
  cols = [x1, x2, y, "year"]
  if name == "k-NN (k=5)":
    return pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(masked[cols]),
                        index=masked.index, columns=cols)
  if name == "MICE":
    return pd.DataFrame(IterativeImputer(random_state=seed, max_iter=20).fit_transform(masked[cols]),
                        index=masked.index, columns=cols)
  if name == "MICE (log scale)":
    lg = masked[cols].copy()
    lg[x1] = np.log(lg[x1].clip(lower=1))
    lg[x2] = np.log(lg[x2].clip(lower=0.5))
    lg[y] = np.log(lg[y].clip(lower=1e-4))
    f = pd.DataFrame(IterativeImputer(random_state=seed, max_iter=20).fit_transform(lg),
                     index=masked.index, columns=cols)
    out = masked[cols].copy()
    out[x2] = out[x2].fillna(np.round(np.exp(f[x2])))
    out[y] = out[y].fillna(np.exp(f[y]))
    return out
  raise ValueError(name)


def project(filled, masked, x1, x2, y):
  """Impose the dependency on statistically imputed values."""
  out = filled.copy()
  hx2, hy = masked[x2].isna(), masked[y].isna()
  m = hx2 & ~hy
  out.loc[m, x2] = np.round(masked.loc[m, y] * masked.loc[m, x1])
  m = hy & ~hx2
  out.loc[m, y] = masked.loc[m, x2] / masked.loc[m, x1]
  m = hx2 & hy
  out.loc[m, x2] = np.round(out.loc[m, x2]).clip(lower=0, upper=masked.loc[m, x1])
  out.loc[m, y] = out.loc[m, x2] / masked.loc[m, x1]
  return out


def perturb(raw, truth_ids, cols, kind, level, rng):
  """Return a perturbed copy of the raw SPARQL table (only fully observed rows change)."""
  c1, c2, cy = cols
  r = raw.copy()
  sel = r["_rid"].isin(truth_ids)
  yv = r.loc[sel, cy].astype(float)
  if kind == "round_y":
    q = Decimal(1).scaleb(-int(level))
    r.loc[sel, cy] = [Decimal(str(v)).quantize(q) for v in yv]
  elif kind == "noise_y":
    nv = (yv * (1 + rng.normal(0, level, len(yv)))).clip(0, 1)
    r.loc[sel, cy] = [Decimal(str(v)).quantize(Decimal("0.0001")) for v in nv]
  elif kind == "noise_x1":
    v1 = r.loc[sel, c1].astype(float)
    nv = np.maximum(np.round(v1 * (1 + rng.normal(0, level, len(v1)))), 1)
    r.loc[sel, c1] = np.maximum(nv, r.loc[sel, c2].astype(float))   # keep x2 <= x1
  elif kind == "inconsistent":
    pick = sel & (rng.random(len(r)) < level)
    v2 = r.loc[pick, c2].astype(float)
    r.loc[pick, c2] = np.round(v2 * rng.uniform(1.1, 1.5, len(v2)) + 1)
    r["_corrupted"] = pick
  return r


def score(rows, method, est, truth, hid, var, label, extra):
  if len(hid) == 0:
    return
  e = est.reindex(hid)
  true = truth.loc[hid]
  got = e.notna()
  err = (e[got] - true[got]).abs()
  ok = err < TOL[label]
  rows.append(dict(**extra, variable=label, method=method, n_hidden=len(hid),
                   coverage=float(got.mean()), exact_of_hidden=float(ok.sum() / len(hid)),
                   wrong_of_hidden=float((~ok).sum() / len(hid)),
                   mae=float(err.mean()) if got.any() else np.nan))


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("-q", "--query", required=True)
  ap.add_argument("-p", "--profile", required=True)
  ap.add_argument("-t", "--training", default="data/training_data.csv")
  ap.add_argument("-o", "--output", default="results/recovery_dependency")
  g = ap.add_mutually_exclusive_group(required=True)
  g.add_argument("-u", "--url")
  g.add_argument("-f", "--file")
  ap.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5])
  ap.add_argument("--repeats", type=int, default=5)
  ap.add_argument("--seed", type=int, default=42)
  a = ap.parse_args()
  logging.basicConfig(level=logging.ERROR)
  os.makedirs(a.output, exist_ok=True)

  pipe, raw = load(a)
  x1, x2, y = pipe.k_vol, pipe.k_suc, pipe.k_rate
  inv = {v: k for k, v in pipe.var_map.items()}
  cols = (inv[x1], inv[x2], inv[y])
  base = pipe.normalize(raw.copy())
  truth = base[base[[x1, x2, y]].notna().all(axis=1)
               & ~base[["y_recovered", "x2_recovered", "inconsistent"]].any(axis=1)]
  truth = truth.set_index("_rid")[[x1, x2, y, "year"]]
  ids = truth.index.values
  print(f"{len(raw)} raw rows; {len(truth)} fully observed rows used as ground truth")
  imputers = ["k-NN (k=5)", "MICE", "MICE (log scale)"]

  def run_once(raw_obs, obs, hide_y, hide_x2, seed, extra, rows):
    rm = raw_obs.copy()
    rm.loc[rm["_rid"].isin(ids[hide_y]), cols[2]] = np.nan
    rm.loc[rm["_rid"].isin(ids[hide_x2]), cols[1]] = np.nan
    rec = pipe.normalize(rm).set_index("_rid")
    methods = {"GraphLens": rec}
    masked = obs.copy()
    masked.loc[ids[hide_y], y] = np.nan
    masked.loc[ids[hide_x2], x2] = np.nan
    for name in imputers:
      f = impute(name, masked, x1, x2, y, seed)
      methods[name] = f
      if name != "MICE (log scale)":
        methods[name + " + projection"] = project(f, masked, x1, x2, y)
    for var, label, hid in ((y, "y", ids[hide_y]), (x2, "x2", ids[hide_x2])):
      for name, frame in methods.items():
        score(rows, name, frame[var], truth[var], hid, var, label, extra)
    return rec

  # Part A: the masking experiment of Table 5 with dependency-aware baselines
  rows = []
  for rate in a.rates:
    for rep in range(a.repeats):
      rng = np.random.default_rng(a.seed + rep)
      for scen in SCENARIOS:
        hide_y = rng.random(len(ids)) < rate if scen in ("mask_y", "mask_both") else np.zeros(len(ids), bool)
        hide_x2 = rng.random(len(ids)) < rate if scen in ("mask_x2", "mask_both") else np.zeros(len(ids), bool)
        run_once(raw, truth, hide_y, hide_x2, a.seed + rep,
                 dict(rate=rate, repeat=rep, scenario=scen), rows)
  part_a = pd.DataFrame(rows)
  part_a.to_csv(os.path.join(a.output, "dependency_baselines_runs.csv"), index=False)
  summ_a = (part_a.groupby(["scenario", "variable", "rate", "method"])
            [["coverage", "exact_of_hidden", "wrong_of_hidden", "mae"]].mean().reset_index())
  summ_a.to_csv(os.path.join(a.output, "dependency_baselines_summary.csv"), index=False)

  # Part B: perturbed observations, 30% of counts or of ratios hidden
  perturbations = [("none", 0), ("round_y", 3), ("round_y", 2), ("noise_y", 0.01), ("noise_y", 0.05),
                   ("noise_x1", 0.01), ("noise_x1", 0.05), ("inconsistent", 0.05)]
  rows, detect = [], []
  for kind, level in perturbations:
    for rep in range(a.repeats):
      rng = np.random.default_rng(a.seed + 100 + rep)
      raw_p = perturb(raw, ids, cols, kind, level, rng) if kind != "none" else raw.copy()
      obs_all = pipe.normalize(raw_p.drop(columns=["_corrupted"], errors="ignore")).set_index("_rid")
      obs = obs_all.loc[ids, [x1, x2, y, "year"]]
      if kind == "inconsistent":
        corr = raw_p.set_index("_rid").loc[ids, "_corrupted"]
        flag = obs_all.loc[ids, "inconsistent"]
        detect.append(dict(repeat=rep, corrupted=int(corr.sum()),
                           flagged_corrupted=float(flag[corr].mean()),
                           flagged_clean=float(flag[~corr].mean())))
      for scen in ("mask_x2", "mask_y"):
        hide = rng.random(len(ids)) < 0.3
        none = np.zeros(len(ids), bool)
        hide_y, hide_x2 = (hide, none) if scen == "mask_y" else (none, hide)
        run_once(raw_p.drop(columns=["_corrupted"], errors="ignore"), obs, hide_y, hide_x2,
                 a.seed + rep, dict(perturbation=kind, level=level, repeat=rep, scenario=scen), rows)
  part_b = pd.DataFrame(rows)
  part_b.to_csv(os.path.join(a.output, "robustness_runs.csv"), index=False)
  summ_b = (part_b.groupby(["perturbation", "level", "scenario", "variable", "method"], sort=False)
            [["coverage", "exact_of_hidden", "wrong_of_hidden", "mae"]].mean().reset_index())
  summ_b.to_csv(os.path.join(a.output, "robustness_summary.csv"), index=False)
  det = pd.DataFrame(detect)
  det.to_csv(os.path.join(a.output, "inconsistency_detection.csv"), index=False)

  pd.set_option("display.width", 200)
  print(summ_a[summ_a.rate == 0.3].round(4).to_string(index=False))
  print(summ_b[summ_b.method.isin(["GraphLens", "MICE (log scale)", "k-NN (k=5) + projection"])]
        .round(4).to_string(index=False))
  print(det.mean().round(4).to_string())
  print(f"\nWritten to {a.output}/")


if __name__ == "__main__":
  main()
