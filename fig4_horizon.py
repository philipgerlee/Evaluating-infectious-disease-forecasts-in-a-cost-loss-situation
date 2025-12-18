import os, re, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from delphi_epidata import Epidata

# ====== CONFIG ======
REPO_DIR           = "./FluSightNetwork-cdc-flusight-ensemble"   # local clone (branch 'first-papers')
MODEL_NAME         = "LANL_DBM"                                   # e.g. "CUBMA", "LANL_DBM"
SEASON_START_WEEK  = 30                                           # season base split (e.g., 30..53 + 1..29)
EVENT_THRESH       = 6.6                                          # event: season peak wILI > this percent
p0_const           = 0.32
BASELINE_CSV       = "./FluSightNetwork-cdc-flusight-ensemble/baselines/wILI_Baseline.csv"
CL_GRID            = np.linspace(0.05, 0.95, 11)                 # C/L grid for VS
#CL_GRID            = np.array([0.2,0.4,0.6,0.8])               # C/L grid for VS

# =====================


ROOT_DIR  = os.path.join(REPO_DIR, "model-forecasts", "component-models")
MODEL_DIR = os.path.join(ROOT_DIR, MODEL_NAME)
FNAME_RE  = re.compile(r"^EW(\d{1,2})-(\d{4})-.*\.csv$", re.I)
NAT_ALIASES = {"us":"US","nat":"US","national":"US","us national":"US","united states":"US"}

# ---------- helpers ----------
def assign_season_base(mmwr_year:int, mmwr_week:int, start_week:int) -> int:
    return mmwr_year if mmwr_week >= start_week else mmwr_year - 1

def load_peak_bins_national(csv_path:str) -> pd.DataFrame:
    """Return national binned 'Season Peak percentage' rows with numeric bins/probs."""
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

# realized peaks per season
peak_by_season = ili.groupby("base")["wili"].max().sort_index()

# ---------- 2) per-season trigger from CSV baseline ----------
# CSV expected columns: location, year, value (percent)  -> per-season baseline trigger level
bl = pd.read_csv(BASELINE_CSV)
bl['location_norm'] = bl['location'].astype(str).str.strip().str.lower()
nat_rows = bl['location_norm'].isin(['us national','us','national','united states','us national'])
bl_nat = bl.loc[nat_rows, ['year','value']].copy()
bl_nat['year'] = bl_nat['year'].astype(int)
bl_nat['value'] = bl_nat['value'].astype(float)
baseline_by_base = dict(zip(bl_nat['year'], bl_nat['value']))  # base year -> threshold %

# Utility: for a given base year, get season slice ordered by (year, week)
def season_slice(base):
    return ili[ili['base'] == base].sort_values(['year','week']).reset_index(drop=True)

# Find the first row (within a season slice) where wILI >= threshold
def first_hit_row(g, thr):
    hit_idx = g.index[g['wili'] >= thr].to_list()
    if not hit_idx:
        return None, None
    i0 = hit_idx[0]
    return i0, g.iloc[i0]

# For a given SHIFT (in weeks) build the (shifted) trigger table
def build_hits_with_shift(shift_weeks):
    rows = []
    for base in sorted(ili['base'].unique()):
        thr = baseline_by_base.get(base, None)
        if thr is None:
            continue
        g = season_slice(base)
        i0, row0 = first_hit_row(g, thr)
        if row0 is None:
            continue
        ishift = i0 + shift_weeks
        # clip to season bounds
        ishift = max(0, min(len(g) - 1, ishift))
        row = g.iloc[ishift]
        rows.append(dict(base=base, year=int(row['year']), week=int(row['week']),
                         trigger=float(thr), hit_index=int(i0), shifted_index=int(ishift)))
    if not rows:
        return pd.DataFrame(columns=['base','year','week','trigger','hit_index','shifted_index']).set_index('base')
    return pd.DataFrame(rows).set_index('base')

# ---------- 3) discover model files (already done above as 'avail') ----------
avail = discover_issue_files(MODEL_DIR)

# ---------- 4) assemble season cases for a given shift ----------
def assemble_cases_for_shift(shift_weeks):
    hits = build_hits_with_shift(shift_weeks)
    cases = []
    for base in hits.index:
        if base not in peak_by_season.index:
            continue
        issue_year = int(hits.loc[base, "year"])
        issue_week = int(hits.loc[base, "week"])
        y = int(peak_by_season.loc[base] > EVENT_THRESH)

        fpath = choose_file_for_issue(avail, issue_year, issue_week)
        if fpath is None:
            continue

        bins = load_peak_bins_national(fpath)
        if bins.empty:
            continue
        p_fore = prob_exceed_from_bins(bins, EVENT_THRESH)
        if not np.isfinite(p_fore):
            continue

        # leave-future-out baseline p0 from prior seasons (1997..base-1)
        prior_peaks = peak_by_season.loc[peak_by_season.index < base]
        if prior_peaks.empty:
            continue
        p0 = float((prior_peaks > EVENT_THRESH).mean())

        cases.append(dict(base=base, issue_year=issue_year, issue_week=issue_week,
                          y=y, p_fore=p_fore, p_base=p0, file=fpath))
    cases = pd.DataFrame(cases).sort_values("base").reset_index(drop=True)
    cases["p_base"] = p0_const
    return cases

# ---------- 5) compute VS for a given cases DataFrame ----------
def vs_curve_from_cases(cases_df, cl_grid):
    Y  = cases_df["y"].to_numpy(dtype=int)
    PF = cases_df["p_fore"].to_numpy(dtype=float)
    P0 = cases_df["p_base"].to_numpy(dtype=float)

    act_f = (PF[:, None] >= cl_grid[None, :]).astype(int)
    act_0 = (P0[:, None] >= cl_grid[None, :]).astype(int)

    cost_f = act_f * cl_grid[None, :] + (1 - act_f) * Y[:, None]
    cost_0 = act_0 * cl_grid[None, :] + (1 - act_0) * Y[:, None]
    cost_p = Y[:, None] * cl_grid[None, :]

    C_f = cost_f.mean(axis=0)
    C_0 = cost_0.mean(axis=0)
    C_p = cost_p.mean(axis=0)

    #print('Cf: ',C_f)
    #print('Cb: ',C_0)
    #print('Cp: ',C_p)

    den = C_0 - C_p
    with np.errstate(divide="ignore", invalid="ignore"):
        VS = (C_0 - C_f) / den
        VS[~np.isfinite(VS)] = np.nan
    return VS

# ---------- 6) build & plot five curves for trigger shifts 0..4 ----------
shifts = [0,1,2,3,4,5]  # weeks after baseline crossing
curves = []
valid_labels = []

for s in shifts:
    cases_s = assemble_cases_for_shift(s)
    if cases_s.empty:
        continue
    VS_s = vs_curve_from_cases(cases_s, CL_GRID)
    curves.append((s, VS_s, len(cases_s)))
    valid_labels.append(s)

if not curves:
    raise RuntimeError("No usable seasons for any shift; check MODEL_NAME / baseline CSV / thresholds.")

plt.figure(figsize=(7.2, 5.0))
for (s, VS_s, n_s) in curves:
    label = f"+{s}w" if s > 0 else f"baseline"
    plt.plot(CL_GRID, VS_s, lw=2, label=label)

plt.axhline(0, ls="--", lw=1, color="grey")
plt.axhline(1, ls="--", lw=1, color="grey")
plt.xlabel("Cost/Loss ratio (C/L)")
plt.ylabel("Value Score VS")
#plt.title(f"VS for {MODEL_NAME} — event: season peak wILI > {EVENT_THRESH}%\n"
          #f"Triggers: baseline crossing, then +1…+4 weeks")
plt.legend()
plt.tight_layout()
safe_name = f"VS_triggers_{MODEL_NAME}.pdf".replace("/", "_")
plt.savefig(safe_name, bbox_inches="tight")
plt.show()
