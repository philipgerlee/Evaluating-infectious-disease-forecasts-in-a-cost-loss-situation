import os, re, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from delphi_epidata import Epidata

# ====== CONFIG ======
REPO_DIR           = "./FluSightNetwork-cdc-flusight-ensemble"  # local clone (branch 'first-papers')
MODEL_A            = "target-type-based-weights"                # forecast being evaluated
MODEL_B            = "Delphi_DeltaDensity_PackageDefaults"      # baseline comparator
SEASON_START_WEEK  = 30
EVENT_THRESH       = 6.6                                        # event: season peak wILI > this percent
BASELINE_CSV       = "./FluSightNetwork-cdc-flusight-ensemble/baselines/wILI_Baseline.csv"
CL_GRID            = np.linspace(0.05, 0.95, 11)                # C/L grid
# =====================

import os, re, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from delphi_epidata import Epidata

# ---------- helpers ----------
FNAME_RE  = re.compile(r"^EW(\d{1,2})-(\d{4})-.*\.csv$", re.I)
NAT_ALIASES = {"us":"US","nat":"US","national":"US","us national":"US","united states":"US"}

def assign_season_base(mmwr_year:int, mmwr_week:int, start_week:int) -> int:
    return mmwr_year if mmwr_week >= start_week else mmwr_year - 1

def load_peak_bins_national(csv_path:str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    needed = {"location","target","type","unit","value"}
    if not needed.issubset(df.columns):
        return pd.DataFrame()
    tgt = df["target"].str.lower().str.strip()
    is_peak = tgt.isin(["peak percentage","season peak percentage"])
    is_bin  = df["type"].str.lower().isin(["bin","binlwr"])
    is_pct  = df["unit"].str.lower().eq("percent")
    loc_norm = df["location"].astype(str).str.strip().str.lower().map(NAT_ALIASES)
    is_nat = loc_norm.notna()
    sub = df[is_peak & is_bin & is_pct & is_nat].copy()
    if sub.empty:
        return pd.DataFrame()
    for c in ("value","bin_start_incl","bin_end_notincl"):
        if c in sub.columns:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna(subset=["value"]).query("value >= 0")
    tot = sub["value"].sum()
    if tot > 0 and not np.isclose(tot, 1.0):
        sub["value"] = sub["value"] / tot
    return sub[["bin_start_incl","bin_end_notincl","value"]].sort_values("bin_start_incl")

def prob_exceed_from_bins(bins_df: pd.DataFrame, threshold: float) -> float:
    if bins_df.empty:
        return np.nan
    p = bins_df.loc[bins_df["bin_start_incl"] >= threshold, "value"].sum()
    return float(np.clip(p, 0.0, 1.0))

def discover_issue_files(model_dir: str):
    found = []
    for p in glob.glob(os.path.join(model_dir, "**", "*.csv"), recursive=True):
        m = FNAME_RE.search(os.path.basename(p))
        if m:
            ew = int(m.group(1)); yy = int(m.group(2))
            found.append((yy, ew, p))
    return found

def choose_file_for_issue(candidates, issue_year: int, issue_week: int) -> str | None:
    same_year = [(ew, p) for (yy, ew, p) in candidates if yy == issue_year]
    if not same_year:
        return None
    le = [(ew, p) for (ew, p) in same_year if ew <= issue_week]
    if le:
        return max(le, key=lambda t: t[0])[1]
    gt = [(ew, p) for (ew, p) in same_year if ew > issue_week]
    if gt:
        return min(gt, key=lambda t: t[0])[1]
    return None

def vs_curve(Y, P_fore, P_base, CL_grid):
    act_f = (P_fore[:, None] >= CL_grid[None, :]).astype(int)
    act_0 = (P_base[:, None] >= CL_grid[None, :]).astype(int)
    cost_f = act_f * CL_grid[None, :] + (1 - act_f) * Y[:, None]
    cost_0 = act_0 * CL_grid[None, :] + (1 - act_0) * Y[:, None]
    cost_p = Y[:, None] * CL_grid[None, :]
    C_f, C_0, C_p = cost_f.mean(axis=0), cost_0.mean(axis=0), cost_p.mean(axis=0)
    den = C_0 - C_p
    with np.errstate(divide="ignore", invalid="ignore"):
        VS = (C_0 - C_f) / den
        VS[~np.isfinite(VS)] = np.nan
    return VS

# ---------- 1) US wILI & seasons ----------
res = Epidata.fluview(regions=['nat'], epiweeks=Epidata.range(199740, 209952))
if res['result'] != 1:
    raise RuntimeError(f"Epidata error: {res}")
ili = pd.DataFrame(res['epidata'])
ili["epiweek"] = ili["epiweek"].astype(int)
ili["wili"]    = ili["wili"].astype(float)
ili["year"]    = ili["epiweek"] // 100
ili["week"]    = ili["epiweek"] % 100
ili["base"]    = [assign_season_base(y,w,SEASON_START_WEEK) for y,w in zip(ili["year"], ili["week"])]

# realized peaks per season (event labels)
peak_by_season = ili.groupby("base")["wili"].max().sort_index()

# ---------- 2) per-season trigger from CSV baseline ----------
bl = pd.read_csv(BASELINE_CSV)
bl['location_norm'] = bl['location'].astype(str).str.strip().str.lower()
nat_rows = bl['location_norm'].isin(['us national','us','national','united states','us national'])
bl_nat = bl.loc[nat_rows, ['year','value']].copy()
bl_nat['year']  = bl_nat['year'].astype(int)
bl_nat['value'] = bl_nat['value'].astype(float)
baseline_by_base = dict(zip(bl_nat['year'], bl_nat['value']))  # base -> trigger threshold

# First-hit table (decision time per season)
rows = []
for base in sorted(ili['base'].unique()):
    thr = baseline_by_base.get(base)
    if thr is None:
        continue
    g = ili[ili['base'] == base].sort_values(['year','week'])
    hit = g[g['wili'] >= thr]
    if hit.empty:
        continue
    first = hit.iloc[0]
    rows.append(dict(base=base, year=int(first['year']), week=int(first['week']), trigger=float(thr)))
hits = pd.DataFrame(rows).set_index('base')

# ---------- 3) Helper to get season probabilities for a given model ----------
def season_probs_for_model(model_name: str, event_thresh: float) -> pd.DataFrame:
    model_dir = os.path.join(REPO_DIR, "model-forecasts", "component-models", model_name)
    cand = discover_issue_files(model_dir)
    out = []
    for base in hits.index:
        if base not in peak_by_season.index:
            continue
        issue_year = int(hits.loc[base, "year"])
        issue_week = int(hits.loc[base, "week"])
        fpath = choose_file_for_issue(cand, issue_year, issue_week)
        if fpath is None:
            continue
        bins = load_peak_bins_national(fpath)
        if bins.empty:
            continue
        p = prob_exceed_from_bins(bins, event_thresh)
        if not np.isfinite(p):
            continue
        y = int(peak_by_season.loc[base] > event_thresh)
        out.append(dict(base=base, y=y, p=p, file=fpath))
    return pd.DataFrame(out).sort_values("base").reset_index(drop=True)

# ---------- 4) Build aligned cases for A and B ----------
cases_A = season_probs_for_model(MODEL_A, EVENT_THRESH)
cases_B = season_probs_for_model(MODEL_B, EVENT_THRESH)

# keep seasons where BOTH have forecasts
common = sorted(set(cases_A["base"]).intersection(set(cases_B["base"])))
cases_A = cases_A[cases_A["base"].isin(common)].sort_values("base").reset_index(drop=True)
cases_B = cases_B[cases_B["base"].isin(common)].sort_values("base").reset_index(drop=True)

if cases_A.empty or cases_B.empty:
    raise RuntimeError("No overlapping seasons with forecasts for both models.")

# Sanity: outcomes must match across A & B
if not np.array_equal(cases_A["y"].to_numpy(), cases_B["y"].to_numpy()):
    raise RuntimeError("Mismatch in event labels between A and B (should not happen).")

Y   = cases_A["y"].to_numpy(dtype=int)
P_A = cases_A["p"].to_numpy(dtype=float)
P_B = cases_B["p"].to_numpy(dtype=float)

# ---------- 5) VS of A relative to B (and optional B relative to A) ----------
VS_A_vs_B = vs_curve(Y, P_A, P_B, CL_GRID)
VS_B_vs_A = vs_curve(Y, P_B, P_A, CL_GRID)   # optional, for context

print(VS_A_vs_B)
print(VS_B_vs_A)

print(f"Seasons used (bases): {common[0]}–{common[-1]}  n={len(common)}")
print(f"Models: A={MODEL_A}, B={MODEL_B}")

# ---------- 6) Plot ----------
plt.figure(figsize=(7.2, 5.0))
plt.plot(CL_GRID, VS_A_vs_B, "b", label=" ")#f"VS({MODEL_A}‖{MODEL_B})")
# Optional: also show the reverse comparison
plt.plot(CL_GRID, VS_B_vs_A, "r--", label=" ")#f"VS({MODEL_B}‖{MODEL_A})", alpha=0.8)

plt.axhline(0, ls="--", lw=1, color="grey")
plt.axhline(1, ls="--", lw=1, color="grey")
plt.xlabel("Cost/Loss ratio (C/L)")
plt.ylabel("Value Score VS")
#plt.title(f"Season Peak > {EVENT_THRESH}%  |  Trigger: first wILI ≥ per-season baseline\n"
#          f"US national, seasons where both models have forecasts")
plt.legend()
plt.tight_layout()
plt.savefig(f"VS_{MODEL_A}_vs_{MODEL_B}.pdf", bbox_inches="tight")
plt.show()
