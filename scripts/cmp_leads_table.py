"""1/3/5/7/10-day comparison baseline on one set of start dates, one truth, one climatology, one ACC definition.

Everything is scored as KAI scores it: daily means (00/06/12/18 UTC) of day d+1 .. d+10 from the start day d, on the
5.625 deg grid, anomalies against the climatology of the training years (stats.npz of --out), ACC and activity with
the diag definition (sums over all start dates first, then the ratio; scripts/diag_stage_filter.py, memory
kai-acc-definitions), RMSE in physical units. Rows:
  - our models: cached forecasts fc_<spec>_<year>.npy of --out (z-scored, start dates arange(0, D - L, --ic-stride))
  - NeuralGCM: <dir>/fields/ic_<ic>.npy from scripts/run_neuralgcm_eval.py --out-step 6 --hours 246 --save-fields
    (12 UTC start, 6-hourly z q t u v on our 12 levels); the daily mean of day d+k is the mean of +24k-12 .. +24k+6 h.
    NeuralGCM has no t2m / msl output: those cells are n/a. Its start dates define the common set.
  - persistence (the daily mean of day d) and climatology
Equal smoothing: for a pair A:B, B is filtered to A's zonal power spectrum (diag_stage_filter.match, per lead,
channel and latitude band) and A is compared with it; + = A better. 95 % bootstrap over start dates.

    python scripts/cmp_leads_table.py --data data/era5_5p625/kai6h --cache data/era5_5p625/kaiday \
        --era5 data/era5_5p625/era5_data --out runs/cmp10/d3 --train-years 2012 2013 2014 2015 --val-year 2016 \
        --test-year 2020 --ic-stride 2 --ngcm "NeuralGCM=runs/cmp10/ngcm_full" \
        --models "D3=fb10-m8_s2memx_incfull-kaix8ro" "KAI=kai_x8ro" --cmp-pairs D3:NeuralGCM D3:KAI --json t.json --md t.md
"""
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import run_kai_tendency as R  # noqa: E402
import diag_stage_filter as D  # noqa: E402
from pgcfm import contract  # noqa: E402
from pgcfm.kai_tend import DYN  # noqa: E402

UNITS = {"t2m": "K", "t850": "K", "z500": "m²/s²", "u850": "m/s", "msl": "hPa", "v850": "m/s", "q700": "g/kg"}
SCALE = {"msl": 0.01, "q700": 1000.0}

p = R.parser()
p.add_argument("--ngcm", nargs="*", default=[], help="NAME=DIR of run_neuralgcm_eval.py --save-fields")
p.add_argument("--models", nargs="*", default=[], help="NAME=SPEC of fc_<SPEC>_<test year>.npy in --out")
p.add_argument("--cmp-pairs", dest="cmp_pairs", nargs="*", default=[], help="A:B equal-smoothing comparisons (+ = A better)")
p.add_argument("--days", type=int, nargs="+", default=[1, 3, 5, 7, 10])
p.add_argument("--vars", nargs="+", default=["t2m", "t850", "z500", "u850", "msl"])
p.add_argument("--start-days", type=int, nargs="*", default=None, help="default: the start days of the first --ngcm")
p.add_argument("--pool", type=int, default=2)
p.add_argument("--boot", type=int, default=1000)
p.add_argument("--json", required=True)
p.add_argument("--md", default=None)
p.add_argument("--title", default=None)
a = p.parse_args()

tr = R.load_years(a, a.train_years)
mean, std, inc, clim = R.stats(a, tr)
del tr
te = np.asarray(R.load_years(a, [a.test_year])[a.test_year])  # (D, 67, H, W) daily means, physical
Dn, L = len(te), a.leads
lat = R.lat_of(os.path.join(a.data, f"{a.test_year}.nc"), te.shape[-2], a.era5)
w = torch.as_tensor(np.cos(np.deg2rad(lat)), dtype=torch.float32)
w = (w / w.mean()).view(1, -1, 1)
ch = {v: contract.CHANNEL_INDEX[v] for v in a.vars}
z = lambda x, c: (x - mean[c]) / (std[c] + R.EPS)  # noqa: E731

ngcm = {}
for s in a.ngcm:
    name, d = s.split("=", 1)
    files = sorted(glob.glob(os.path.join(d, "fields", "ic_*.npy")), key=lambda f: int(f.split("_")[-1][:-4]))
    ngcm[name] = {int(f.split("_")[-1][:-4]): f for f in files}
if a.start_days is not None:
    days = list(a.start_days)
else:
    first = next(iter(ngcm.values()))
    days = [(ic - 2) // 4 for ic in first]
for name, m in ngcm.items():
    have = {(ic - 2) // 4 for ic in m}
    miss = [d for d in days if d not in have]
    if miss:
        print(f"{name}: start days {miss} missing, using the common set only", flush=True)
        days = [d for d in days if d in have]
days = [d for d in days if d + max(a.days) < Dn]
N = len(days)
print(f"{N} start days of {a.test_year}: {days}", flush=True)

# anomaly fields per row: name -> {var: (N, leads, H, W)} float32 (NaN where a model has no such variable)
leads = a.days
clim_a = {v: np.stack([np.stack([z(clim[(d + k) % len(clim)][c], c) for k in leads]) for d in days])
          for v, c in ch.items()}
truth = {v: np.stack([np.stack([z(te[d + k][c], c) for k in leads]) for d in days]) - clim_a[v] for v, c in ch.items()}
rows = {}
rows["persistence"] = {v: np.stack([np.stack([z(te[d][c], c) for _ in leads]) for d in days]) - clim_a[v]
                       for v, c in ch.items()}
rows["climatology"] = {v: np.zeros_like(truth[v]) for v in ch}
for s in a.models:
    name, spec = s.split("=", 1)
    y = np.load(os.path.join(a.out, f"fc_{spec}_{a.test_year}.npy"), mmap_mode="r")
    ics = np.arange(0, Dn - L, a.ic_stride)
    assert y.shape[0] == len(ics) and y.shape[1] == L, (spec, y.shape, len(ics))
    pos = {int(d): i for i, d in enumerate(ics)}
    assert all(d in pos for d in days), f"{spec}: start days not in its forecasts (ic stride {a.ic_stride})"
    rows[name] = {v: np.stack([np.asarray(y[pos[d], [k - 1 for k in leads], DYN.index(c)], np.float32) for d in days])
                  - clim_a[v] for v, c in ch.items()}
for name, m in ngcm.items():
    out = {v: [] for v in ch}
    for d in days:
        f = np.load(m[4 * d + 2], mmap_mode="r")  # (T, 60, H, W), 6-hourly from 12 UTC of day d
        for v, c in ch.items():
            if c >= 60:
                out[v].append(np.full((len(leads),) + te.shape[-2:], np.nan, np.float32))
                continue
            out[v].append(np.stack([z(np.asarray(f[4 * k - 2:4 * k + 2, c], np.float64).mean(0), c) for k in leads]))
    rows[name] = {v: np.stack(out[v]).astype(np.float32) - clim_a[v] for v in ch}
    # the grid orientation: NeuralGCM's 0 h state must be close to the 12 UTC truth of day d (not to a flipped field)
    f0 = np.load(m[4 * days[0] + 2], mmap_mode="r")[0, contract.CHANNEL_INDEX["z500"]]
    print(f"{name}: z500 at 0 h vs daily mean of the start day: rms diff {np.sqrt(((f0 - te[days[0]][contract.CHANNEL_INDEX['z500']]) ** 2).mean()):.0f} "
          f"(flipped {np.sqrt(((f0[::-1] - te[days[0]][contract.CHANNEL_INDEX['z500']]) ** 2).mean()):.0f})", flush=True)


def terms(x, v):
    if np.isnan(x).any():
        return None
    return D.terms(torch.from_numpy(x[:, :, None]), torch.from_numpy(truth[v][:, :, None]), w)  # (N, leads, 1)


def score(T, v, ix=None):
    s = (lambda k: T[k][:, :, 0].mean(0)) if ix is None else (lambda k: T[k][ix][:, :, 0].mean(0))  # noqa: E731
    sc = SCALE.get(v, 1.0) * std[ch[v]]
    return np.sqrt(s("mse")) * sc, s("pt") / np.sqrt(s("pp") * s("tt") + 1e-30), np.sqrt(s("pp") / s("tt"))


res = {"year": a.test_year, "start_days": days, "n": N, "leads": leads, "vars": a.vars, "units": UNITS,
       "acc_definition": "diag (sums over start dates, then the ratio)", "rows": {}, "pairs": {}}
TT = {name: {v: terms(r[v], v) for v in ch} for name, r in rows.items()}
for name in rows:
    res["rows"][name] = {}
    for v in ch:
        if TT[name][v] is None:
            res["rows"][name][v] = None
            continue
        r, c, act = score(TT[name][v], v)
        res["rows"][name][v] = {"rmse": r.tolist(), "acc": c.tolist(), "act": act.tolist()}
rng = np.random.default_rng(0)
boot = [rng.integers(0, N, N) for _ in range(a.boot)]
for pr in a.cmp_pairs:
    A, B = pr.split(":")
    o = {}
    for v in ch:
        if TT[A][v] is None or TT[B][v] is None:
            o[v] = None
            continue
        TA = torch.from_numpy(truth[v][:, :, None])
        mB = D.match(torch.from_numpy(rows[B][v][:, :, None]), torch.from_numpy(rows[A][v][:, :, None]), a.pool)
        TM = D.terms(mB, TA, w)
        ent = {}
        for key, Tb in (("raw", TT[B][v]), ("equal_smoothing", TM)):
            ra, ca, _ = score(TT[A][v], v); rb, cb, actb = score(Tb, v)
            bs = []
            for ix in boot:
                r1, c1, _ = score(TT[A][v], v, ix); r2, c2, _ = score(Tb, v, ix)
                bs.append(np.stack([100 * (1 - r1 / r2), c1 - c2]))
            lo, hi = np.percentile(np.stack(bs), [2.5, 97.5], axis=0)
            ent[key] = {"gain_pct": (100 * (1 - ra / rb)).tolist(), "gain_lo": lo[0].tolist(), "gain_hi": hi[0].tolist(),
                        "dacc": (ca - cb).tolist(), "dacc_lo": lo[1].tolist(), "dacc_hi": hi[1].tolist(),
                        "b_rmse": rb.tolist(), "b_acc": cb.tolist(), "b_act": actb.tolist()}
        o[v] = ent
    res["pairs"][pr] = o
os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
with open(a.json, "w") as f:
    json.dump(res, f, indent=1)

# markdown
L_ = [f"# {a.title or 'Comparison baseline, lead days ' + '/'.join(map(str, leads))}", "",
      f"{a.test_year}, {N} start days (daily means of day d+k; NeuralGCM from 12 UTC of day d), 5.625 deg grid, "
      "climatology of the training years. ACC = diag definition. n/a = the model has no such output.", ""]
for v in a.vars:
    L_ += [f"## {v} ({UNITS.get(v, '')})", "", "| model | " + " | ".join(f"day {k} RMSE / ACC / act" for k in leads) + " |",
           "|---|" + "---|" * len(leads)]
    for name in rows:
        e = res["rows"][name][v]
        if e is None:
            L_.append(f"| {name} | " + " | ".join("n/a" for _ in leads) + " |")
            continue
        d = 0 if v in ("z500",) else 2
        L_.append(f"| {name} | " + " | ".join(
            f"{e['rmse'][j]:.{d}f} / {e['acc'][j]:.3f} / {e['act'][j]:.2f}" if name != "climatology" else f"{e['rmse'][j]:.{d}f} / - / -"
            for j in range(len(leads))) + " |")
    L_.append("")
if a.cmp_pairs:
    L_ += ["## Pairs: RMSE gain % (+ = first model better) [95 %], ACC difference", ""]
    for pr, o in res["pairs"].items():
        L_ += [f"### {pr}", "", "| variable | kind | " + " | ".join(f"day {k}" for k in leads) + " |", "|---|---|" + "---|" * len(leads)]
        for v in a.vars:
            if o[v] is None:
                continue
            for key in ("raw", "equal_smoothing"):
                e = o[v][key]
                L_.append(f"| {v} | {key} | " + " | ".join(
                    f"{e['gain_pct'][j]:+.1f} [{e['gain_lo'][j]:+.1f}, {e['gain_hi'][j]:+.1f}], ACC {e['dacc'][j]:+.3f}"
                    for j in range(len(leads))) + " |")
        L_.append("")
if a.md:
    with open(a.md, "w") as f:
        f.write("\n".join(L_) + "\n")
print("\n".join(L_))
