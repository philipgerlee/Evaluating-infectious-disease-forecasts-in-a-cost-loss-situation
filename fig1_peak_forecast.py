# --- CONFIGURE ME ---
REPO_DIR     = "./model-forecasts"   # local clone of the first-papers branch
MODEL_NAME   = "CUBMA"                            # e.g., "CUBMA", "LANL-DBM", "ReichLab-KDE"
ISSUE_YEAR   = 2012                                # epiweek year of the forecast issuance
ISSUE_WEEK   = 47                                  # epiweek week-of-year of issuance (MMWR)
# ---------------------

import os, re, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Optional: fetch realized wILI via Delphi Epidata
try:
    from delphi_epidata import Epidata
    HAVE_EPIDATA = True
except Exception:
    HAVE_EPIDATA = False

ROOT_DIR = os.path.join(REPO_DIR, "model-forecasts/component-models")
MODEL_DIR = os.path.join(ROOT_DIR, MODEL_NAME)

NAT_ALIASES = {"us":"US","nat":"US","national":"US","us national":"US","united states":"US"}

##VS helpers##
# ---- VS helpers (paste after imports) ----
THRESH = 6.6      # event: peak wILI > 6%
START_WEEK = 30   # season split (use 30 or your preference)

def prob_exceed_from_bins(bins_df, threshold=THRESH):
    """Pr(peak > threshold) from binned 'Season Peak %' forecast."""
    df = bins_df.copy().dropna(subset=['value'])
    df['value'] = df['value'].astype(float)
    if 'bin_start_incl' not in df.columns:
        raise ValueError("Missing 'bin_start_incl' in forecast bins.")
    df['bin_start_incl'] = pd.to_numeric(df['bin_start_incl'], errors='coerce')

    p = df.loc[df['bin_start_incl'] >= threshold, 'value'].sum()
    tot = df['value'].sum()
    if tot > 0 and not np.isclose(tot, 1.0):
        p = p / tot
    return float(np.clip(p, 0.0, 1.0))

def assign_season_base(mmwr_year, mmwr_week, start_week=START_WEEK):
    """Return base year of the season for a given MMWR year/week."""
    return mmwr_year if mmwr_week >= start_week else mmwr_year - 1

def realized_and_baseline(issue_year, issue_week, threshold=THRESH, start_week=START_WEEK):
    """
    Returns:
      y        : 0/1 realized indicator that season peak > threshold
      p0       : baseline probability from *all prior seasons*
      peak_cur : realized seasonal peak (%)
    """
    if not HAVE_EPIDATA:
        raise RuntimeError("delphi_epidata not available. `pip install delphi-epidata`.")

    # Pull a long range once (adjust if you want shorter)
    res = Epidata.fluview(regions=['nat'], epiweeks=Epidata.range(199740, 209952))
    if res['result'] != 1:
        raise RuntimeError(f"Epidata error: {res}")

    f = pd.DataFrame(res['epidata'])
    f['epiweek'] = f['epiweek'].astype(int)
    f['wili'] = f['wili'].astype(float)
    f['year'] = f['epiweek'] // 100
    f['week'] = f['epiweek'] % 100
    f['base_season'] = [assign_season_base(y, w, start_week) for y, w in zip(f['year'], f['week'])]

    # Peak per season
    peak_by_season = f.groupby('base_season')['wili'].max()

    cur_base = assign_season_base(issue_year, issue_week, start_week)
    if cur_base not in peak_by_season.index:
        raise RuntimeError("No wILI data for the issue season.")

    peak_cur = float(peak_by_season.loc[cur_base])
    y = int(peak_cur > threshold)

    hist = peak_by_season[peak_by_season.index < cur_base]
    if len(hist) == 0:
        raise RuntimeError("No prior seasons to form a baseline.")
    p0 = float((hist > threshold).mean())
    return y, p0, peak_cur

def value_score_curve(p_fore, y, p_base, n=201):
    """
    Single-case VS curve across CL in (0,1). Returns (CLs, VS).
    VS undefined where baseline already perfect (denominator 0) -> NaN.
    """
    CLs = np.linspace(1e-6, 1-1e-6, n)
    act_f = (p_fore >= CLs).astype(int)
    act_b = (p_base >= CLs).astype(int)

    # realized cost with loss L=1
    cost_f = act_f * CLs + (1 - act_f) * y
    cost_b = act_b * CLs + (1 - act_b) * y
    cost_perf = y * CLs  # perfect acts iff y=1

    denom = cost_b - cost_perf
    with np.errstate(divide='ignore', invalid='ignore'):
        VS = (cost_b - cost_f) / denom
        VS[~np.isfinite(VS)] = np.nan
    return CLs, VS
# ---- end VS helpers ----


#forecast extraction helpers##
def season_from_epiweek(year:int, week:int)->str:
    # Season label YY1/YY2 using CDC convention: season starts at MMWR week 40
    base = year if week >= 40 else year - 1
    return f"{base}-{base+1}"

def parse_issue_week_from_name(name:str):
    """
    Try to extract (year, week) from filenames like 'EW50-Model-2017-12-15.csv'
    or anything containing 'EW##' and a 4-digit year.
    Returns (year, week) or (None, None) if not found.
    """
    w = None
    m_w = re.search(r'(?:^|[_-])EW(\d{1,2})(?:[_-]|$)', name, flags=re.I)
    if m_w:
        w = int(m_w.group(1))
    yrs = re.findall(r'20\d{2}', name)
    y = int(yrs[0]) if yrs else None
    return (y, w)

import os, re, glob

#FNAME_RE = re.compile(r"EW(\d{1,2})-(\d{4})-.*\.csv$", re.I)
FNAME_RE = re.compile(r"EW(\d{1,2})-(\d{4})-.*\.csv$", re.I)

def find_issue_file(model_dir: str, issue_year: int, issue_week: int) -> str:
    """
    Select a forecast CSV under model_dir matching the requested (issue_year, issue_week)
    based on filenames like 'EW43-2013-<MODEL>.csv'.

    Preference order:
      1) exact match (year == issue_year AND week == issue_week)
      2) same year, largest week <= issue_week
      3) same year, smallest week > issue_week
      4) otherwise: closest (year,week) overall by absolute week difference,
         breaking ties by absolute year difference.
    """
    candidates = []
    for p in glob.glob(os.path.join(model_dir, "**", "*.csv"), recursive=True):
        m = FNAME_RE.search(os.path.basename(p))
        if not m:
            continue
        w = int(m.group(1))
        y = int(m.group(2))
        candidates.append((y, w, p))

    if not candidates:
        raise FileNotFoundError(f"No files matching 'EW##-YYYY-*.csv' under {model_dir}")

    # 1) exact
    exact = [p for (y, w, p) in candidates if y == issue_year and w == issue_week]
    if exact:
        return exact[0]

    # same year subset
    same_year = [(w, p) for (y, w, p) in candidates if y == issue_year]
    if same_year:
        # 2) largest week <= issue_week
        le = [(w, p) for (w, p) in same_year if w <= issue_week]
        if le:
            le.sort(key=lambda t: t[0], reverse=True)
            return le[0][1]
        # 3) smallest week > issue_week
        gt = [(w, p) for (w, p) in same_year if w > issue_week]
        if gt:
            gt.sort(key=lambda t: t[0])
            return gt[0][1]

    # 4) fallback: closest overall
    # score by absolute week distance first, then absolute year distance
    scored = [ (abs(w - issue_week), abs(y - issue_year), p) for (y, w, p) in candidates ]
    scored.sort(key=lambda t: (t[0], t[1]))
    return scored[0][2]


def load_peak_bins_national(csv_path:str):
    """
    Load a forecast CSV and return the national binned distribution for Season Peak Percentage.
    Returns a DataFrame with columns: bin_start_incl, bin_end_notincl, value, target
    """
    df = pd.read_csv(csv_path, dtype=str)
    d = df.rename(columns={c: c.strip().lower() for c in df.columns})

    needed = {"location","target","type","unit","value"}
    if not needed.issubset(d.columns):
        raise ValueError(f"Missing required columns in {csv_path}")

    tgt = d["target"].str.lower().str.strip()
    is_peak = tgt.isin(["peak percentage","season peak percentage"])
    is_bin  = d["type"].str.lower().eq("bin") | d["type"].str.lower().eq("binlwr")
    is_pct  = d["unit"].str.lower().eq("percent")

    loc_norm = d["location"].astype(str).str.strip().str.lower().map(NAT_ALIASES)
    is_nat = loc_norm.notna()

    sub = d[is_peak & is_bin & is_pct & is_nat].copy()
    if sub.empty:
        raise ValueError(f"No national binned peak-percentage rows in {csv_path}")

    # numeric
    for c in ("value","bin_start_incl","bin_end_notincl"):
        if c in sub.columns:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")

    # Some files may encode bins differently; drop NA edges if present but keep value>=0
    sub = sub.dropna(subset=["value"]).query("value >= 0").copy()

    # Normalize so probabilities sum to 1 per (file, location) just in case
    total = sub["value"].sum()
    if total > 0 and not np.isclose(total, 1.0):
        sub["value"] = sub["value"] / total

    return sub[["bin_start_incl","bin_end_notincl","value","target"]].sort_values("bin_start_incl")

def epiweek_to_season_label(epiweek:int):
    y, w = epiweek//100, epiweek%100
    return season_from_epiweek(y, w)

def realized_season_peak_wili(issue_year:int, issue_week:int):
    """Fetch national wILI and return the *seasonal* peak (%) for the season containing the issue week."""
    if not HAVE_EPIDATA:
        raise RuntimeError("delphi_epidata not available. Install with `pip install delphi-epidata`.")
    season = season_from_epiweek(issue_year, issue_week)
    base = int(season.split('-')[0])

    # Pull from week 30 of base year through week 30 of next year (wide net)
    start_ew = base*100 + 30
    end_ew   = (base+1)*100 + 30
    res = Epidata.fluview(regions=['nat'], epiweeks=Epidata.range(start_ew, end_ew))
    if res['result'] != 1:
        raise RuntimeError(f"Epidata error: {res}")
    f = pd.DataFrame(res['epidata'])
    f["epiweek"] = f["epiweek"].astype(int)
    f["wili"] = f["wili"].astype(float)

    # Season window (CDC ~ week 40 -> week 20); use a pragmatic cut:
    season_mask = ((f["epiweek"]//100 == base) & (f["epiweek"]%100 >= 30)) | \
                  ((f["epiweek"]//100 == base+1) & (f["epiweek"]%100 <= 30))
    wili_season = f.loc[season_mask, "wili"]
    if wili_season.empty:
        raise RuntimeError("No wILI data in season window.")
    return wili_season.max()

#end forecast extraction helpers###


# ---------- RUN ----------
season = season_from_epiweek(ISSUE_YEAR, ISSUE_WEEK)
issue_file = find_issue_file(MODEL_DIR, ISSUE_YEAR, ISSUE_WEEK)
print(f"Selected forecast file:\n  {issue_file}\n  Season: {season}")

#Extract forecast bins
forecast_bins = load_peak_bins_national(issue_file)
print(f"Forecast bins loaded: {len(forecast_bins)} rows")
print(forecast_bins)

#Calculate VS
# ---- compute VS inputs and plot VS ----
p_fore = prob_exceed_from_bins(forecast_bins, THRESH)
y, p_base, peak_cur = realized_and_baseline(ISSUE_YEAR, ISSUE_WEEK, THRESH, START_WEEK)

print(f"Forecast Pr(peak > {THRESH}%): {p_fore:.3f}")
print(f"Baseline p0 (prior seasons):   {p_base:.3f}")
print(f"Realized seasonal peak:        {peak_cur:.2f}%  -> y={y}")

CLs, VS = value_score_curve(p_fore, y, p_base)

# plt.figure(figsize=(8,4))
# plt.plot(CLs, VS)
# plt.axhline(0, linestyle="--")
# plt.axhline(1, linestyle="--")
# plt.xlabel("Cost/Loss ratio (C/L)")
# plt.ylabel("Value Score VS(CL)")
# plt.title(f"VS for event 'peak wILI > {THRESH}%' — {MODEL_NAME} at {ISSUE_YEAR}{ISSUE_WEEK:02d}")
# plt.tight_layout()
# plt.show()
# ---- end VS block ----



# realized peak
if HAVE_EPIDATA:
    peak_wili = realized_season_peak_wili(ISSUE_YEAR, ISSUE_WEEK)
    print(f"Realized seasonal peak wILI: {peak_wili:.2f}%")
else:
    peak_wili = None
    print("WARNING: delphi_epidata not installed; skipping realized peak.")

# ---------- PLOT ----------
# One chart: forecast distribution vs realized peak (vertical line)
threshold=6.6
x = forecast_bins["bin_start_incl"].to_numpy()
widths = (forecast_bins["bin_end_notincl"] - forecast_bins["bin_start_incl"]).to_numpy()
p = forecast_bins["value"].to_numpy()

colors = np.where(x >= threshold, 'C1', 'C0')

plt.figure(figsize=(9,4.5))
# bar plot: probability mass per bin
plt.bar(x, p, color=colors,width=widths, align="edge")
if peak_wili is not None:
    #plt.axvline(peak_wili, linestyle="--")
    #plt.text(peak_wili, plt.ylim()[1]*0.9, f"Realized peak: {peak_wili:.2f}%", rotation=90, va="top")
    plt.axvline(threshold, linestyle="--")
    plt.text(threshold+0.1, plt.ylim()[1]*0.9, "Severe season theshold = 6.6%", rotation=90, va="top")
plt.xlim([0,10])
plt.xlabel("Season peak percentage (wILI %)")
plt.ylabel("Forecast probability")
plt.title(f"{MODEL_NAME}: Season Peak % forecast at epiweek {ISSUE_YEAR}{ISSUE_WEEK:02d} (Season {season})")
plt.tight_layout()
plt.savefig("prob_forecast.pdf")
plt.show()
