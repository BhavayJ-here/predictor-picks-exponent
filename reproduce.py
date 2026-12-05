# results/ is the analysed data. The notebook's saved outputs predate relabelling world A0's
# one-block gap keys one horizon up (README.txt), so its printed 180 runs and -2.00 slope are
# stale. This recomputes the paper's numbers from results/ without retraining.

import glob
import json
import os

import numpy as np
import pandas as pd

PRIMARY = ["identity", "mlp_res", "mlp_res2"]
THRESH, NBOOT, SEED = 0.90, 2000, 20261108


def hit(curve):
    for row in curve:
        if row[1] >= THRESH:
            return int(row[0])
    return None


def budget_for(eg):
    b = np.ceil(3.0 * 4000.0 * (0.69 / eg) ** 2.24 / 500.0) * 500
    return int(np.clip(b, 8000, 150000))


rows = []
for path in sorted(glob.glob(os.path.join("results", "*.json"))):
    rec = json.load(open(path))
    for key, run in rec["runs"].items():
        variant, gap, _ = key.split("|")
        gap = int(gap)
        step = hit(run["curve"])
        rows.append(dict(world=rec["world_id"], family=rec["family"],
                         variant=variant, gap=gap,
                         eg=rec["eigengap"][str(gap)], budget=run["budget"],
                         steps=step if step is not None else run["budget"],
                         censored=step is None))

d = pd.DataFrame(rows)
p = d[d.variant.isin(PRIMARY)].copy()
p["x"] = np.log10(p.eg)
p["y"] = np.log10(p.steps)

print(f"runs {len(d)}  primary {len(p)}  worlds {p.world.nunique()}  "
      f"censored {int(p.censored.sum())}")

stats = {}
for (w, v), g in p.groupby(["world", "variant"]):
    xd, yd = g.x - g.x.mean(), g.y - g.y.mean()
    stats[(w, v)] = (float((xd * yd).sum()), float((xd * xd).sum()))


def pooled(variant, counts):
    num = sum(k * stats[(w, variant)][0] for w, k in counts.items())
    den = sum(k * stats[(w, variant)][1] for w, k in counts.items())
    return num / den


def within(variant):
    g = p[p.variant == variant]
    xd = g.x - g.groupby("world").x.transform("mean")
    yd = g.y - g.groupby("world").y.transform("mean")
    return float((xd * yd).sum() / (xd * xd).sum())


rng = np.random.default_rng(SEED)
worlds = np.array(sorted(p.world.unique()))
boot = {v: [] for v in PRIMARY}
for _ in range(NBOOT):
    pick = worlds[rng.integers(0, len(worlds), size=len(worlds))]
    counts = pd.Series(pick).value_counts().to_dict()
    for v in PRIMARY:
        boot[v].append(pooled(v, counts))

print("\narm          slope        95% CI")
for v in PRIMARY:
    a = np.array(boot[v])
    print(f"{v:12s} {within(v):+.3f}  "
          f"[{np.percentile(a, 2.5):+.3f}, {np.percentile(a, 97.5):+.3f}]")

print("\ncontrast                    mean        95% CI")
for a, b in [("mlp_res", "identity"), ("mlp_res2", "identity"), ("mlp_res2", "mlp_res")]:
    diff = np.array(boot[a]) - np.array(boot[b])
    print(f"{a} - {b:10s} {diff.mean():+.3f}  "
          f"[{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]")

r = (p[p.variant.isin(["mlp_res", "mlp_res2"])]
     .groupby(["family", "gap", "variant"]).steps.mean().unstack("variant"))
r["ratio"] = r.mlp_res2 / r.mlp_res
print(f"\ndepth ratio mlp_res2 / mlp_res  {r.ratio.min():.2f} to {r.ratio.max():.2f}  "
      f"mean speed-up {100 * (1 - r.ratio).mean():.0f}%")

print("\nA0 mlp_res budgets")
for _, r in d[(d.world == "A0") & (d.variant == "mlp_res")].sort_values("gap").iterrows():
    ok = "ok" if r.budget == budget_for(r.eg) else "MISMATCH"
    print(f"  g={r.gap:<3d} stored {r.budget:>7d}  budget_for {budget_for(r.eg):>7d}  {ok}")
