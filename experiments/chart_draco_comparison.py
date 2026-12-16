#!/usr/bin/env python3
"""Chart choices of the Draco 2 visualization recommender for GraphLens's shape descriptors.

Draco (Moritz et al. 2019; Yang et al. 2023) encodes visualization design knowledge as
constraints and returns the lowest-cost chart for a data schema and a set of fields. For
every distinct shape descriptor, this script builds a small table with exactly the
properties that the descriptor states (temporal column, number of numeric columns,
bounded or skewed values, low or high cardinality, one or many rows per key, location),
asks Draco for its best chart with one encoding per column, and maps the answer to a
chart family that can be compared with GraphLens's chart types.

Needs: pip install draco==2.0.1 clingo==5.6.2 pandas   (a separate environment)
  python3 experiments/chart_draco_comparison.py -i descriptors.csv -o draco_choices.csv
The input CSV needs a column 'descriptor'; the output adds draco_mark, draco_encoding and
draco_family.
"""
import argparse

import numpy as np
import pandas as pd
from draco import Draco, answer_set_to_dict, dict_to_facts, schema_from_dataframe


def synth_table(descriptor, seed=0):
  """A table with the properties stated by a GraphLens shape descriptor."""
  t = set(descriptor.split())
  rng = np.random.default_rng(seed)
  k = 3 if "__numeric_3plus" in t else next((int(x[-1]) for x in t if x.startswith("__numeric_")), 0)
  key = None
  if "__geo" in t:
    key, ncat = "location", 40
  elif "__lowcard" in t or "__highcard" in t:
    key, ncat = "category", 8 if "__lowcard" in t else 60
  if key and "__one_row_per_key" in t:
    n = ncat
  elif key:
    n = 400
  else:
    n = 30
  cols = {}
  if "__temporal" in t:
    years = np.arange(1990, 1990 + (30 if key is None else 20))
    cols["year"] = pd.to_datetime(rng.choice(years, n).astype(str) if key else years[:n].astype(str))
  if key:
    labels = [f"{key}_{i}" for i in range(ncat)]
    cols[key] = labels if n == ncat else rng.choice(labels, n)
  for i in range(k):
    if i == 0 and "__bounded" in t:
      v = rng.beta(0.6, 4, n) if ("__skewed" in t and k == 1) else rng.beta(2, 5, n)
    elif "__skewed" in t:
      v = rng.lognormal(5, 1.5, n)
    else:
      v = rng.normal(100, 15, n)
    cols[f"value_{i + 1}"] = v
  return pd.DataFrame(cols)


def _kind(e):
  f = e.get("field") or ""
  if f == "year":
    return "T"                                  # temporal
  if f in ("category", "location"):
    return "C"                                  # categorical or location
  if e.get("aggregate"):
    return "A"                                  # aggregated value (mean, count, ...)
  if e.get("binning"):
    return "B"                                  # binned value
  return "Q"                                    # raw quantitative value


def family(mark, enc):
  """Map a Draco chart to a chart family by what its two position channels show, so that
  it can be compared with GraphLens's seven chart types (Box and violin plots form one
  family, Distribution; Draco has no map type)."""
  pos = sorted(_kind(e) for e in enc if e.get("channel") in ("x", "y"))
  if mark in ("line", "area") or ("T" in pos and any(k in pos for k in "QAB")):
    return "Line"                               # a value over time
  if mark == "rect" or pos == ["C", "T"]:
    return "Heatmap"                            # category x time matrix
  if "C" in pos and ("A" in pos or mark == "bar"):
    return "Bar"                                # one value per category
  if "C" in pos and any(k in pos for k in "QB"):
    return "Distribution"                       # all values per category
  if pos.count("Q") + pos.count("B") >= 2:
    return "Scatter"                            # two numeric axes
  return "Distribution"                         # one numeric or temporal axis


def recommend(d, df):
  facts = dict_to_facts(schema_from_dataframe(df))
  spec = facts + ["entity(view,root,v0).", "entity(mark,v0,m0)."]
  for i, c in enumerate(df.columns):
    spec += [f"entity(encoding,m0,e{i}).", f"attribute((encoding,field),e{i},{c})."]
  model = next(iter(d.complete_spec(spec, models=1)), None)
  if model is None:
    return None, None
  m = answer_set_to_dict(model.answer_set)["view"][0]["mark"][0]
  return m["type"], m.get("encoding", [])


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("-i", "--input", required=True)
  ap.add_argument("-o", "--output", required=True)
  a = ap.parse_args()
  src = pd.read_csv(a.input)
  d = Draco()
  out = {}
  for desc in sorted(src["descriptor"].dropna().unique()):
    mark, enc = recommend(d, synth_table(desc))
    out[desc] = dict(draco_mark=mark,
                     draco_encoding=" ".join(f"{e.get('channel')}:{e.get('field')}"
                                             f"{':' + e['aggregate'] if e.get('aggregate') else ''}"
                                             f"{':bin' if e.get('binning') else ''}" for e in (enc or [])),
                     draco_family=family(mark, enc or []) if mark else "None")
  res = src.join(src["descriptor"].map(out).apply(pd.Series))
  res.to_csv(a.output, index=False)
  print(pd.DataFrame(out).T.to_string())


if __name__ == "__main__":
  main()
