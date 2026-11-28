"""Step 7: batch scoring for deployment - the early-warning list for the newest quarter.

Loads the production XGBoost classifier saved by 06_final_analysis.py, reads the newest quarter from
data/capstone.db, and scores every bank x country x exposure-class book for the risk that its defaulted-
exposure ratio (DER) rises by more than 0.10 percentage points next quarter.

Run:  python src/07_score_quarter.py [YYYY-MM-DD]      (default: latest quarter in the database)
Outputs (reports/):
  early_warning_<quarter>.csv   one row per book: raw score, calibrated probability, alert flag, top-3 drivers
  dashboard.html                self-contained supervisor dashboard (open in any browser)
"""
import json
import sys
import html
import numpy as np
import pandas as pd
import xgboost as xgb
from config import ROOT
from db import query

REP, MOD = ROOT / "reports", ROOT / "models"
FEATS = ["unemp", "d_unemp", "gdp_growth", "hpi_growth", "inflation", "lt_rate", "log_assets", "cet1_ratio", "stage2_share"]
SHORT = {"Corporates": "Corp", "Retail secured by real estate": "RE", "Retail qualifying revolving": "QRRE", "Other retail": "OthRet"}
LABEL = {"unemp": "Unemployment rate", "d_unemp": "Change in unemployment", "gdp_growth": "GDP growth",
         "hpi_growth": "House-price growth", "inflation": "Inflation", "lt_rate": "Long-term interest rate",
         "log_assets": "Bank size", "cet1_ratio": "CET1 capital ratio", "stage2_share": "Stage 2 loan share",
         "der": "Current default ratio", "d_der_c": "Last change in default ratio", "cross_border": "Cross-border book",
         "Corp": "Corporate class", "QRRE": "Credit-card class", "OthRet": "Other-retail class"}


def load_quarter(q=None):
    q = q or query("SELECT MAX(quarter_end) q FROM panel_eu_irb").q[0]
    cond = " AND ".join(f"{c} IS NOT NULL" for c in FEATS + ["d_der"])
    df = query(f"SELECT * FROM panel_eu_irb WHERE quarter_end = ? AND {cond}", params=(q,))
    return q, df


def score(df, meta):
    lo, hi = meta["d_der_clip"]
    df["d_der_c"] = df.d_der.clip(lo, hi)
    for c, s in SHORT.items():
        df[s] = (df.exposure_class == c).astype(int)
    X = df[meta["features"]]
    booster = xgb.Booster(); booster.load_model(MOD / "xgb_classifier.json")
    dm = xgb.DMatrix(X)
    df["score"] = booster.predict(dm)
    df["probability"] = np.interp(df.score, meta["calibration_x"], meta["calibration_y"])
    df["alert"] = (df.score >= meta["cutoff"]).astype(int)
    contrib = booster.predict(dm, pred_contribs=True)[:, :-1]          # SHAP values (log-odds), bias dropped
    top = np.argsort(-contrib, axis=1)[:, :3]
    feats = meta["features"]
    for k in range(3):
        df[f"driver_{k + 1}"] = [LABEL[feats[j]] for j in top[:, k]]
        df[f"driver_{k + 1}_shap"] = contrib[np.arange(len(df)), top[:, k]].round(3)
    return df.sort_values("score", ascending=False)


def dashboard(q, df, meta, path):
    n, a = len(df), int(df.alert.sum())
    by_cls = df.groupby("exposure_class").agg(books=("alert", "size"), alerts=("alert", "sum"),
                                              mean_p=("probability", "mean")).reset_index()
    by_cty = (df.groupby("cpty_country").agg(books=("alert", "size"), alerts=("alert", "sum"))
                .assign(share=lambda t: t.alerts / t.books).sort_values("alerts", ascending=False).head(12).reset_index())
    top = df[df.orig_exp >= 10].head(25)            # material books only (EUR 10m+)
    e = html.escape
    rows = "".join(
        f"<tr><td>{i + 1}</td><td class=mono>{e(r.lei[:8])}…</td><td>{e(r.nsa)}</td><td>{e(r.cpty_country)}</td>"
        f"<td>{e(r.exposure_class)}</td><td class=num>{r.orig_exp:,.0f}</td><td class=num>{r.der:.2f}</td>"
        f"<td class=num>{">95%" if r.probability > 0.95 else f"{r.probability:.0%}"}</td><td>{e(r.driver_1)}; {e(r.driver_2)}; {e(r.driver_3)}</td></tr>"
        for i, r in enumerate(top.itertuples()))
    mx = max(by_cty.alerts.max(), 1)
    bars = "".join(f"<div class=bar><span class=lab>{e(r.cpty_country)}</span><span class=track>"
                   f"<span class=fill style='width:{100 * r.alerts / mx:.0f}%'></span></span>"
                   f"<span class=val>{r.alerts} of {r.books}</span></div>" for r in by_cty.itertuples())
    cls = "".join(f"<tr><td>{e(r.exposure_class)}</td><td class=num>{r.books}</td><td class=num>{r.alerts}</td>"
                  f"<td class=num>{r.mean_p:.0%}</td></tr>" for r in by_cls.itertuples())
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>EU IRB Early-Warning Dashboard</title><style>
:root{{--bg:#f7f6f2;--card:#fff;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--acc:#2a78d6;--warn:#eb6834}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,Segoe UI,Arial,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:24px 16px}} h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:15px;margin:0 0 10px}}
.sub{{color:var(--ink2);margin:0 0 18px}} .grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
.k{{font-size:26px;font-weight:650}} .kl{{color:var(--ink2);font-size:12.5px}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}}
th{{color:var(--ink2);font-weight:600}} .num{{text-align:right;font-variant-numeric:tabular-nums}} .mono{{font-family:ui-monospace,monospace}}
.bar{{display:grid;grid-template-columns:34px 1fr 72px;align-items:center;gap:8px;margin:5px 0}}
.track{{background:var(--line);border-radius:4px;height:12px;display:block}} .fill{{background:var(--warn);border-radius:4px;height:12px;display:block}}
.val{{color:var(--ink2);font-size:12px;text-align:right}} .note{{color:var(--ink2);font-size:12px;margin-top:10px}}
@media(max-width:760px){{.grid{{grid-template-columns:1fr 1fr}}.two{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>EU IRB books: early-warning list for the next quarter</h1>
<p class=sub>Scored from the {e(str(q))} reporting date with the XGBoost classifier ({e(meta['trained_on'])}).
An alert means the model expects the defaulted-exposure ratio to rise by more than {meta['rise_threshold_pp']} pp next quarter.</p>
<div class=grid>
<div class=card><div class=k>{n:,}</div><div class=kl>books scored</div></div>
<div class=card><div class=k>{a:,}</div><div class=kl>books flagged (score &ge; {meta['cutoff']:.3f})</div></div>
<div class=card><div class=k>{a / n:.0%}</div><div class=kl>share flagged</div></div>
<div class=card><div class=k>{df.probability.mean():.0%}</div><div class=kl>average calibrated probability of a rise</div></div>
</div>
<div class=two>
<div class=card><h2>Alerts by borrower country (top 12)</h2>{bars}</div>
<div class=card><h2>Alerts by exposure class</h2><table><tr><th>Class</th><th class=num>Books</th><th class=num>Alerts</th><th class=num>Mean prob.</th></tr>{cls}</table>
<p class=note>Test-period performance: AUC 0.719, recall 71%, precision 34% (about one true rise in three alerts).
Alerts are a review list for analysts, not a loss forecast.</p></div>
</div>
<div class=card><h2>Top 25 material books (exposure &ge; EUR 10m) by risk score</h2>
<table><tr><th>#</th><th>Bank (LEI)</th><th>Home</th><th>Country</th><th>Class</th><th class=num>Exposure EUR m</th><th class=num>DER %</th><th class=num>Prob.</th><th>Main drivers (SHAP)</th></tr>{rows}</table>
<p class=note>Full list: reports/early_warning_{e(str(q))}.csv. Probability = isotonic-calibrated score. Drivers are the three inputs that pushed the score up the most.</p></div>
</main></body></html>"""
    path.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    meta = json.load(open(MOD / "model_meta.json"))
    q, df = load_quarter(sys.argv[1] if len(sys.argv) > 1 else None)
    out = score(df, meta)
    cols = ["lei", "nsa", "cpty_country", "exposure_class", "quarter_end", "orig_exp", "der", "score", "probability", "alert",
            "driver_1", "driver_1_shap", "driver_2", "driver_2_shap", "driver_3", "driver_3_shap"]
    f = REP / f"early_warning_{q}.csv"
    out[cols].round(4).to_csv(f, index=False)
    dashboard(q, out, meta, REP / "dashboard.html")
    print(f"Scored {len(out):,} books for {q}: {int(out.alert.sum()):,} alerts -> {f.name}, dashboard.html")
