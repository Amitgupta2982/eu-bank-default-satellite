"""Step 6: final-report analyses on top of 05_models.py.

Adds (1) training vs test metrics for every model, (2) a deep-learning challenger (multilayer perceptron),
(3) a Huber-loss XGBoost and random forests, (4) probability calibration, (5) rolling-origin validation,
(6) robustness: books >= EUR 10 million, country groups, rise threshold, and (7) the final production model
used by 07_score_quarter.py.

Run:  python src/06_final_analysis.py      (after 00_build_db.py and 05_models.py)
Outputs (reports/): final_train_test.csv, final_tests.json, final_rolling.csv, final_robustness.csv,
          final_threshold.csv, figures/fig_confusion.png, figures/fig_roc_final.png, figures/fig_split.png,
          models/xgb_classifier.json, models/model_meta.json
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import ROOT, FIG, SEED
from db import load_panel

REP = ROOT / "reports"
MOD = ROOT / "models"; MOD.mkdir(exist_ok=True)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, GOLD = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
FEATS = ["unemp", "d_unemp", "gdp_growth", "hpi_growth", "inflation", "lt_rate", "log_assets", "cet1_ratio", "stage2_share"]
SHORT = {"Corporates": "Corp", "Retail secured by real estate": "RE", "Retail qualifying revolving": "QRRE", "Other retail": "OthRet"}
F = FEATS + ["der", "d_der_c", "cross_border", "Corp", "QRRE", "OthRet"]
TRAIN_END, VAL_START = pd.Timestamp("2024-03-31"), pd.Timestamp("2023-06-30")
T05 = json.load(open(REP / "tests.json"))           # tuned settings from 05_models.py
CEE = {"BG", "CZ", "EE", "HR", "HU", "LT", "LV", "PL", "RO", "SI", "SK"}


def style(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)


def prepare(min_exp=None, thr=0.10):
    p = load_panel()
    p["fe"] = p.lei + "|" + p.exposure_class
    p["cell"] = p.lei + "|" + p.cpty_country + "|" + p.exposure_class
    for c, s in SHORT.items():
        p[s] = (p.exposure_class == c).astype(int)
    if min_exp:
        p = p[p.orig_exp >= min_exp]
    cc = p.dropna(subset=FEATS + ["d_der"]).copy()
    lo, hi = cc.d_der.quantile([.01, .99]); cc["y"] = cc.d_der.clip(lo, hi)
    r = cc.dropna(subset=["d_der_next"]).copy()
    r["rise"] = (r.d_der_next > thr).astype(int)
    tr, te = r[r.quarter_end <= TRAIN_END].copy(), r[r.quarter_end > TRAIN_END].copy()
    lo_t, hi_t = tr.d_der_next.quantile([.01, .99]); lo_x, hi_x = tr.d_der.quantile([.01, .99])
    for d in (tr, te):
        d["y_next"] = d.d_der_next.clip(lo_t, hi_t); d["d_der_c"] = d.d_der.clip(lo_x, hi_x)
    return cc, tr, te, (lo_x, hi_x)


# ---------------------------------------------------------------- models
def xgb_reg(**kw):
    s = T05["xgb_reg"]
    return xgb.XGBRegressor(n_estimators=s["n_trees"], max_depth=s["depth"], learning_rate=s["lr"], min_child_weight=s["mcw"],
                            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, n_jobs=2, **kw)


def xgb_clf(spw, n=None):
    s = T05["xgb_clf"]
    return xgb.XGBClassifier(n_estimators=n or s["n_trees"], max_depth=s["depth"], learning_rate=s["lr"], min_child_weight=s["mcw"],
                             subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw, random_state=SEED, n_jobs=2)


def mlp_reg():
    return MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, learning_rate_init=1e-3, max_iter=500,
                        early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=SEED)


def mlp_clf():
    return MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, learning_rate_init=1e-3, max_iter=500,
                         early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=SEED)


def best_thr(y, s):
    ths = np.quantile(s, np.linspace(0.05, 0.95, 91))
    return float(ths[int(np.argmax([f1_score(y, s >= t) for t in ths]))])


def delong(y, s1, s2):
    def comps(sc):
        P, N = sc[y == 1], sc[y == 0]; m_, n_ = len(P), len(N)
        allr = stats.rankdata(np.r_[P, N])
        v10 = (allr[:m_] - stats.rankdata(P)) / n_; v01 = 1 - (allr[m_:] - stats.rankdata(N)) / m_
        return v10.mean(), v10, v01
    a1, v10a, v01a = comps(s1); a2, v10b, v01b = comps(s2)
    S = np.cov(np.vstack([v10a, v10b])) / len(v10a) + np.cov(np.vstack([v01a, v01b])) / len(v01a)
    z = (a1 - a2) / np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return float(a1), float(a2), float(z), float(2 * stats.norm.sf(abs(z)))


def dm(e1, e2, cluster):
    d = np.abs(e1) - np.abs(e2)
    m = sm.OLS(d, np.ones(len(d))).fit(cov_type="cluster", cov_kwds={"groups": pd.Series(cluster).astype("category").cat.codes})
    return float(d.mean()), float(m.tvalues[0]), float(m.pvalues[0])


def run_rq34(tr, te, full=True):
    """Fit all RQ3/RQ4 models on the training period; return train/test metrics and test predictions."""
    fit_tr, val = tr[tr.quarter_end < VAL_START], tr[tr.quarter_end >= VAL_START]
    sc = StandardScaler().fit(tr[F]); Xtr, Xte = sc.transform(tr[F]), sc.transform(te[F])
    rows, preds, probs = [], {}, {}
    # ---- RQ3 regression
    reg_models = {"No-change baseline": None,
                  "Linear satellite (OLS)": "ols",
                  "XGBoost regressor": xgb_reg(),
                  "XGBoost, Huber loss": xgb_reg(objective="reg:pseudohubererror", huber_slope=0.5),
                  "Random forest regressor": RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5, n_jobs=2, random_state=SEED),
                  "MLP regressor (deep learning)": mlp_reg()}
    if not full:
        reg_models = {k: v for k, v in reg_models.items() if k in ("No-change baseline", "Linear satellite (OLS)", "XGBoost regressor")}
    for name, m in reg_models.items():
        if m is None:
            ptr, pte = np.zeros(len(tr)), np.zeros(len(te))
        elif m == "ols":
            o = sm.OLS(tr.y_next, sm.add_constant(tr[F])).fit()
            ptr, pte = o.predict(sm.add_constant(tr[F])).values, o.predict(sm.add_constant(te[F])).values
        elif "MLP" in name:
            m.fit(Xtr, tr.y_next); ptr, pte = m.predict(Xtr), m.predict(Xte)
        else:
            m.fit(tr[F], tr.y_next); ptr, pte = m.predict(tr[F]), m.predict(te[F])
        preds[name] = pte
        for split, y, pr in [("train", tr.y_next.values, ptr), ("test", te.y_next.values, pte)]:
            rows.append(dict(task="RQ3", model=name, split=split, rmse=np.sqrt(np.mean((y - pr) ** 2)), mae=np.mean(np.abs(y - pr))))
    # ---- RQ4 classification
    ytr, yte = tr.rise.values, te.rise.values
    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    sc_f = StandardScaler().fit(fit_tr[F])
    clf_models = {"Logistic regression": ("logit", LogisticRegression(class_weight="balanced", max_iter=2000)),
                  "XGBoost classifier": ("tree", xgb_clf(spw)),
                  "Random forest classifier": ("tree", RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features=0.5, class_weight="balanced_subsample", n_jobs=2, random_state=SEED)),
                  "MLP classifier (deep learning)": ("scaled", mlp_clf())}
    if not full:
        clf_models = {k: v for k, v in clf_models.items() if k in ("Logistic regression", "XGBoost classifier")}
    rows.append(dict(task="RQ4", model="Naive: flag all", split="test", auc=0.5, brier=yte.mean() * (1 - yte.mean()),
                     precision=yte.mean(), recall=1.0, f1=2 * yte.mean() / (1 + yte.mean())))
    for name, (kind, m) in clf_models.items():
        # cut-off chosen on the tuning quarters with a model fitted on the fitting sample
        mv = type(m)(**m.get_params())
        if kind == "tree":
            mv.fit(fit_tr[F], fit_tr.rise); sv = mv.predict_proba(val[F])[:, 1]
        else:
            mv.fit(sc_f.transform(fit_tr[F]), fit_tr.rise); sv = mv.predict_proba(sc_f.transform(val[F]))[:, 1]
        thr = best_thr(val.rise.values, sv)
        if kind == "tree":
            m.fit(tr[F], ytr); str_, ste = m.predict_proba(tr[F])[:, 1], m.predict_proba(te[F])[:, 1]
        else:
            m.fit(Xtr, ytr); str_, ste = m.predict_proba(Xtr)[:, 1], m.predict_proba(Xte)[:, 1]
        probs[name] = (ste, thr)
        for split, y, s in [("train", ytr, str_), ("test", yte, ste)]:
            yp = s >= thr
            rows.append(dict(task="RQ4", model=name, split=split, auc=roc_auc_score(y, s), brier=brier_score_loss(y, s),
                             precision=precision_score(y, yp), recall=recall_score(y, yp), f1=f1_score(y, yp), cutoff=thr))
    return pd.DataFrame(rows), preds, probs


if __name__ == "__main__":
    out = {}
    cc, tr, te, dlim = prepare()
    res, preds, probs = run_rq34(tr, te)
    res.round(4).to_csv(REP / "final_train_test.csv", index=False)
    print(res.round(4).to_string())

    # ---- formal tests on the test set
    yt, cells, yte = te.y_next.values, te.cell.values, te.rise.values
    for name in ["XGBoost regressor", "XGBoost, Huber loss", "Random forest regressor", "MLP regressor (deep learning)"]:
        out[f"DM {name} vs OLS"] = dm(yt - preds["Linear satellite (OLS)"], yt - preds[name], cells)
    out["DM Huber XGBoost vs no-change"] = dm(yt - preds["No-change baseline"], yt - preds["XGBoost, Huber loss"], cells)
    out["DM XGBoost vs no-change"] = dm(yt - preds["No-change baseline"], yt - preds["XGBoost regressor"], cells)
    for name in ["XGBoost classifier", "Random forest classifier", "MLP classifier (deep learning)"]:
        out[f"DeLong {name} vs logit"] = delong(yte, probs[name][0], probs["Logistic regression"][0])
    out["DeLong RF vs XGBoost"] = delong(yte, probs["Random forest classifier"][0], probs["XGBoost classifier"][0])
    out["DeLong XGBoost vs MLP"] = delong(yte, probs["XGBoost classifier"][0], probs["MLP classifier (deep learning)"][0])

    # ---- calibration of the XGBoost classifier (isotonic, fitted on the tuning quarters)
    fit_tr, val = tr[tr.quarter_end < VAL_START], tr[tr.quarter_end >= VAL_START]
    spw = (tr.rise == 0).sum() / (tr.rise == 1).sum()
    mc = xgb_clf(spw).fit(fit_tr[F], fit_tr.rise)
    iso = IsotonicRegression(out_of_bounds="clip").fit(mc.predict_proba(val[F])[:, 1], val.rise)
    s_cal = iso.predict(probs["XGBoost classifier"][0])
    out["calibration"] = dict(brier_raw=brier_score_loss(yte, probs["XGBoost classifier"][0]),
                              brier_calibrated=brier_score_loss(yte, s_cal), base=float(yte.mean() * (1 - yte.mean())),
                              mean_pred_raw=float(probs["XGBoost classifier"][0].mean()), mean_pred_cal=float(s_cal.mean()),
                              actual_rate=float(yte.mean()))

    # ---- rolling-origin validation: refit before each test quarter on all earlier origins
    r_all = pd.concat([tr, te])
    roll = []
    for q in sorted(te.quarter_end.unique()):
        trq, teq = r_all[r_all.quarter_end < q], r_all[r_all.quarter_end == q]
        spwq = (trq.rise == 0).sum() / (trq.rise == 1).sum()
        cx = xgb_clf(spwq).fit(trq[F], trq.rise)
        sc_q = StandardScaler().fit(trq[F])
        lg = LogisticRegression(class_weight="balanced", max_iter=2000).fit(sc_q.transform(trq[F]), trq.rise)
        rx = xgb_reg().fit(trq[F], trq.y_next.clip(*trq.y_next.quantile([.01, .99])))
        o = sm.OLS(trq.y_next, sm.add_constant(trq[F])).fit()
        roll.append(dict(origin=str(pd.Timestamp(q).date()), n=len(teq), rise_rate=teq.rise.mean(),
                         auc_xgb=roc_auc_score(teq.rise, cx.predict_proba(teq[F])[:, 1]),
                         auc_logit=roc_auc_score(teq.rise, lg.predict_proba(sc_q.transform(teq[F]))[:, 1]),
                         mae_xgb=np.mean(np.abs(teq.y_next - rx.predict(teq[F]))),
                         mae_ols=np.mean(np.abs(teq.y_next - o.predict(sm.add_constant(teq[F])))),
                         mae_nochange=np.mean(np.abs(teq.y_next))))
    roll = pd.DataFrame(roll); roll.round(4).to_csv(REP / "final_rolling.csv", index=False); print(roll.round(4))

    # ---- robustness: books >= EUR 10 million (RQ2-RQ4), country groups (RQ1-RQ2), rise threshold (RQ4)
    def fe_coef(df, xcols, term):
        d = df[["y"] + xcols] - df.groupby("fe")[["y"] + xcols].transform("mean")
        m = sm.OLS(d.y, d[xcols]).fit(cov_type="cluster", cov_kwds={"groups": df.cpty_country.astype("category").cat.codes})
        adj = np.sqrt((len(df) - len(xcols)) / (len(df) - len(xcols) - df.fe.nunique()))
        G = df.cpty_country.nunique(); t = m.params[term] / (m.bse[term] * adj)
        return float(m.params[term]), float(m.bse[term] * adj), float(2 * stats.t.sf(abs(t), G - 1)), int(len(df)), int(G)
    X1 = FEATS + ["cross_border", "trend"]
    def add_int(df):
        for c in ["Corp", "QRRE", "OthRet"]:
            df[f"dU_x_{c}"] = df.d_unemp * df[c]
        return df
    X2 = X1 + ["dU_x_Corp", "dU_x_QRRE", "dU_x_OthRet"]
    rob = []
    cc10, tr10, te10, _ = prepare(min_exp=10)
    rob.append(("RQ2 interaction, books >= EUR 10m",) + fe_coef(add_int(cc10), X2, "dU_x_OthRet"))
    for grp, mask in [("core", ~cc.cpty_country.isin(CEE)), ("CEE", cc.cpty_country.isin(CEE))]:
        sub = add_int(cc[mask].copy())
        rob.append((f"RQ1 d_unemp, {grp} countries",) + fe_coef(sub, X1, "d_unemp"))
        rob.append((f"RQ2 interaction, {grp} countries",) + fe_coef(sub, X2, "dU_x_OthRet"))
    rob = pd.DataFrame(rob, columns=["check", "coef", "se", "p", "n", "clusters"])
    res10, preds10, probs10 = run_rq34(tr10, te10, full=False)
    t10 = res10[res10.split == "test"]
    out["eur10m_rq34"] = dict(
        mae_ols=float(t10[t10.model == "Linear satellite (OLS)"].mae.iloc[0]), mae_xgb=float(t10[t10.model == "XGBoost regressor"].mae.iloc[0]),
        mae_nochange=float(t10[t10.model == "No-change baseline"].mae.iloc[0]),
        dm=dm(te10.y_next.values - preds10["Linear satellite (OLS)"], te10.y_next.values - preds10["XGBoost regressor"], te10.cell.values),
        delong=delong(te10.rise.values, probs10["XGBoost classifier"][0], probs10["Logistic regression"][0]), n_test=int(len(te10)))
    rob.round(4).to_csv(REP / "final_robustness.csv", index=False); print(rob.round(4))
    thr_rows = []
    for thr in (0.05, 0.10, 0.25):
        _, trt, tet, _ = prepare(thr=thr)
        rt, _, pt = run_rq34(trt, tet, full=False)
        d = delong(tet.rise.values, pt["XGBoost classifier"][0], pt["Logistic regression"][0])
        thr_rows.append(dict(threshold=thr, rise_rate=tet.rise.mean(), auc_xgb=d[0], auc_logit=d[1], z=d[2], p=d[3]))
    thr_rows = pd.DataFrame(thr_rows); thr_rows.round(4).to_csv(REP / "final_threshold.csv", index=False); print(thr_rows.round(4))

    # ---- figures: confusion matrix (best RQ4 model) and ROC with all classifiers
    ste, thr = probs["XGBoost classifier"]
    cm = confusion_matrix(yte, ste >= thr)
    out["confusion_xgb"] = dict(tn=int(cm[0, 0]), fp=int(cm[0, 1]), fn=int(cm[1, 0]), tp=int(cm[1, 1]), cutoff=thr)
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=220)
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f3f0", BLUE]))
    labels = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]:,}\n({100 * cm[i, j] / cm.sum():.1f}% of records)", ha="center", va="center",
                    fontsize=11, color="white" if cm[i, j] > cm.max() * 0.6 else INK)
    ax.set_xticks([0, 1], ["No warning", "Warning"]); ax.set_yticks([0, 1], ["No rise", "Rise > 0.10 pp"])
    ax.set_xlabel("XGBoost prediction (test set)"); ax.set_ylabel("Actual next quarter")
    for s in ax.spines.values():
        s.set_visible(False)
    plt.tight_layout(); plt.savefig(FIG / "fig_confusion.png", facecolor="white", bbox_inches="tight", pad_inches=0.1); plt.close()

    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=220)
    for name, col, ls in [("XGBoost classifier", BLUE, "-"), ("Random forest classifier", GREEN, "-."),
                          ("MLP classifier (deep learning)", GOLD, ":"), ("Logistic regression", ORANGE, "--")]:
        fpr, tpr, _ = roc_curve(yte, probs[name][0])
        ax.plot(fpr, tpr, ls, color=col, lw=2, label=f"{name.replace(' (deep learning)', ' (DL)')} (AUC = {roc_auc_score(yte, probs[name][0]):.3f})")
    ax.plot([0, 1], [0, 1], ":", color=INK2, lw=1, label="No skill (AUC = 0.500)")
    ax.set_xlabel("False positive rate (share of non-rises flagged)"); ax.set_ylabel("True positive rate (share of rises caught)")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right"); style(ax, "both")
    plt.tight_layout(); plt.savefig(FIG / "fig_roc_final.png", facecolor="white", bbox_inches="tight", pad_inches=0.1); plt.close()

    # ---- data-split timeline (origin quarters used for fitting, tuning, testing and live scoring)
    allq = load_panel()[["quarter_end", "rise_next"]]
    cnt = allq.groupby("quarter_end").size()
    seg = lambda q: ("Live scoring" if q > te.quarter_end.max() else "Test" if q > TRAIN_END
                     else "Tuning" if q >= VAL_START else "Fitting")
    cols = {"Fitting": BLUE, "Tuning": GOLD, "Test": ORANGE, "Live scoring": GREEN}
    fig, ax = plt.subplots(figsize=(7.6, 3.4), dpi=220)
    for i, (q, n) in enumerate(cnt.items()):
        ax.bar(i, n, color=cols[seg(q)], width=0.8)
    ax.set_xticks(range(len(cnt))); ax.set_xticklabels([q.strftime("%b %y") for q in cnt.index], rotation=60, fontsize=8.5)
    ax.set_ylabel("Records (all cells)")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=c) for c in cols.values()], list(cols), frameon=False, ncol=4, fontsize=9,
              loc="upper center", bbox_to_anchor=(0.5, 1.16)); style(ax)
    plt.tight_layout(); plt.savefig(FIG / "fig_split.png", facecolor="white", bbox_inches="tight", pad_inches=0.1); plt.close()

    # ---- production model for deployment: refit on every labelled record (origins up to Mar 2025)
    r_all = pd.concat([tr, te])
    spw_all = (r_all.rise == 0).sum() / (r_all.rise == 1).sum()
    prod = xgb_clf(spw_all).fit(r_all[F], r_all.rise)
    prod.save_model(MOD / "xgb_classifier.json")
    json.dump(dict(features=F, cutoff=thr, rise_threshold_pp=0.10, trained_on=f"{len(r_all)} records, origins to {r_all.quarter_end.max().date()}",
                   d_der_clip=[float(dlim[0]), float(dlim[1])], scale_pos_weight=float(spw_all), xgboost=xgb.__version__,
                   calibration_x=[float(v) for v in iso.X_thresholds_], calibration_y=[float(v) for v in iso.y_thresholds_]),
              open(MOD / "model_meta.json", "w"), indent=1)
    json.dump(out, open(REP / "final_tests.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
