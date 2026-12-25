"""
論文實驗 (v3):以校準過的定義偵測「影響市場」的貼文

標籤:S_k > q,k ∈ {D1 (1 分鐘淨位移), E5 (5 分鐘內最大偏離)};q = 訓練期貼文之對照時點 S 的第 95 百分位。
切分:逐月滾動。測試月 M = 4..12;訓練 = M 之前;驗證 = 3..M−1 月的樣本外分數 (選超參數、定判定門檻)。
輸出 out/v3_results.json、out/v3_scores_*.parquet           用法: python run_v3.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import QuantileRegressor

import tmlib as T

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
TEST = list(range(4, 13))
BASE = dict(kind="text", prep="stop", weight="ltfidf", ngram=(1, 2))
FAM = {
    "Multinomial NB": [dict(BASE, weight="tf", clf="MNB", hp=a) for a in (0.1, 0.5, 1.0)],
    "kNN": [dict(BASE, clf="kNN", hp=k) for k in (5, 15, 30)],
    "線性 SVM": [dict(BASE, clf="SVM", hp=c) for c in (0.01, 0.1, 1.0)],
    "邏輯斯迴歸": [dict(BASE, clf="LR", hp=c) for c in (0.1, 1.0, 10.0)],
}
FIXED = {
    "關鍵字規則": dict(kind="keyword"),
    "市場狀態": dict(kind="market"),
    "權重:二元": dict(BASE, weight="binary", clf="LR", hp=1.0),
    "權重:tf": dict(BASE, weight="tf", clf="LR", hp=1.0),
    "權重:1+log tf": dict(BASE, weight="logtf", clf="LR", hp=1.0),
    "權重:(1+log tf)×idf": dict(BASE, clf="LR", hp=1.0),
    "只用 unigram": dict(BASE, ngram=(1, 1), clf="LR", hp=1.0),
    "加 Porter stemming": dict(BASE, prep="stem", clf="LR", hp=1.0),
    "χ² 選 200 詞": dict(BASE, fs="chi2", k=200, clf="LR", hp=1.0),
    "χ² 選 1000 詞": dict(BASE, fs="chi2", k=1000, clf="LR", hp=1.0),
}


def qfit(ctrl, k, feats=("sigpre", "sigseas"), tau=0.95):
    cols = [f"{f}_{k}" for f in feats]
    d = ctrl.dropna(subset=[k] + cols)
    if not cols:
        q = float(d[k].quantile(tau))
        return lambda df, pre="": np.full(len(df), q)
    qr = QuantileRegressor(quantile=tau, alpha=0, solver="highs").fit(d[cols].values, d[k].values)
    f = lambda df, pre="": qr.intercept_ + df[[pre + c for c in cols]].values @ qr.coef_  # noqa: E731
    f.coef, f.intercept = qr.coef_.tolist(), float(qr.intercept_)
    return f


def market_cols(d, k):
    d["mk_sig"] = np.log(d[f"sigpre_{k}"])
    d["mk_seas"] = np.log(d[f"sigseas_{k}"])
    d["mk_pre"] = np.log1p(d[f"b12_{k}"].fillna(d[f"b12_{k}"].median()))
    d["mk_night"] = (d["session"] == "night").astype(float)
    T.MARKET_COLS = ["mk_sig", "mk_seas", "mk_pre", "mk_night"]
    return d


def walk_scores(d, y_by_month, cfgs, allposts):
    rows = []
    for mth in range(3, 13):
        tr, te = d[d["month"] < mth], d[d["month"] == mth]
        ytr, yte = y_by_month[mth][tr.index].values, y_by_month[mth][te.index].values
        out = {"idx": te.index.values, "month": mth, "day": te["day"].values, "y": yte, "prev_tr": ytr.mean()}
        for name, cf in cfgs.items():
            out[name] = T.model_scores(cf, tr, ytr, te, allposts[allposts["month"] < mth])
        rows.append(pd.DataFrame(out))
    return pd.concat(rows, ignore_index=True)


def fold_labels(d, ctrl, k, feats=("sigpre", "sigseas"), tau=0.95):
    """每個測試月 m:Q95 只用「所屬貼文在 m 月之前」的對照時點估計,再套到所有貼文。"""
    out = {}
    for mth in range(3, 13):
        q = qfit(ctrl[ctrl["owner_month"] < mth], k, feats, tau)
        out[mth] = pd.Series((d[k].values > q(d)).astype(int), index=d.index)
    return out


def run(c, ctrl, allposts, k, tau=0.95, full=True):
    d = c.dropna(subset=[k, f"sigpre_{k}", f"sigseas_{k}"]).copy()
    d = market_cols(d, k)
    Y = fold_labels(d, ctrl, k, tau=tau)
    fams = FAM if full else {"邏輯斯迴歸": FAM["邏輯斯迴歸"]}
    fixed = FIXED if full else {"關鍵字規則": FIXED["關鍵字規則"], "市場狀態": FIXED["市場狀態"]}
    cfgs = {**{f"{f}|{i}": cf for f, L in fams.items() for i, cf in enumerate(L)}, **fixed}
    S = walk_scores(d, Y, cfgs, allposts)

    def to_pct(name_by_month):
        pct, flag = [], []
        for mth in TEST:
            nm = name_by_month[mth]
            val, te = S[S["month"] < mth], S[S["month"] == mth]
            p = np.searchsorted(np.sort(val[nm].values), te[nm].values) / len(val)
            pct.append(p + 1e-9 * te[nm].rank().values)
            flag.append(p > 1 - te["prev_tr"].iloc[0])
        return np.concatenate(pct), np.concatenate(flag)

    te = S[S["month"].isin(TEST)]
    y, days = te["y"].values, te["day"].values
    res, final, picks = {}, {}, {}
    for f, L in fams.items():
        pick = {}
        for mth in TEST:
            val = S[S["month"] < mth]
            perf = {i: np.nanmean([T.auc(g["y"].values, g[f"{f}|{i}"].values) for _, g in val.groupby("month")
                                   if g["y"].sum() > 0]) for i in range(len(L))}
            pick[mth] = f"{f}|{max(perf, key=perf.get)}"
        final[f] = to_pct(pick)
        picks[f] = {mth: L[int(v.split('|')[1])]["hp"] for mth, v in pick.items()}
    for nm in fixed:
        final[nm] = to_pct({mth: nm for mth in TEST})
    for nm, (s, flag) in final.items():
        r = dict(n=int(len(y)), pos=int(y.sum()), auc=T.auc(y, s), ap=T.avg_prec(y, s), **T.prf(y, flag),
                 flagged=int(flag.sum()))
        r["auc_lo"], r["auc_hi"] = T.boot_ci(lambda i: T.auc(y[i], s[i]), days, 1000)
        r["ap_lo"], r["ap_hi"] = T.boot_ci(lambda i: T.avg_prec(y[i], s[i]), days, 1000)
        r.update({f"day_{a}": b for a, b in T.per_day(y, s, days).items()})
        res[nm] = r
    sig = {}
    for a in [f for f in ("邏輯斯迴歸", "線性 SVM") if f in final]:
        sig[a] = {}
        for b in ("關鍵字規則", "市場狀態"):
            sa, sb = final[a][0], final[b][0]
            sig[a][b] = dict(auc=T.paired_p(lambda i: T.auc(y[i], sa[i]), lambda i: T.auc(y[i], sb[i]), days, 2000),
                             ap=T.paired_p(lambda i: T.avg_prec(y[i], sa[i]), lambda i: T.avg_prec(y[i], sb[i]), days, 2000))
        sig[a]["隨機"] = dict(auc=float(max(np.mean([T.auc(y[i], final[a][0][i]) <= 0.5 for i in T.day_boot(days, 2000)]), 1 / 2000)))
    if full:
        pd.DataFrame({"idx": te["idx"].values, "month": te["month"].values, "day": days, "y": y,
                      **{nm: v[0] for nm, v in final.items()}}).to_parquet(OUT / f"v3_scores_{k}.parquet", index=False)
    by_month = [dict(month=int(mth), n=int((te["month"] == mth).sum()), pos=int(te.loc[te["month"] == mth, "y"].sum()),
                     n_train=int((d["month"] < mth).sum()), pos_train=int(Y[mth][d.index[d["month"] < mth]].sum()))
                for mth in TEST]
    out = dict(models=res, sig=sig, picks=picks, by_month=by_month, prevalence=float(y.mean()), n_all=int(len(d)), tau=tau)
    if full:
        qall = qfit(ctrl, k, tau=tau)
        yall = (d[k].values > qall(d)).astype(int)
        v = T.vectorizer("binary", (1, 2), 3)
        X = v.fit_transform(d["tok_stop"])
        voc = np.array(v.get_feature_names_out())
        sc = T.fs_scores(X, yall, "chi2")
        r1, r0 = np.asarray(X[yall == 1].mean(0)).ravel(), np.asarray(X[yall == 0].mean(0)).ravel()
        sc[r1 <= r0] = -1
        out["terms"] = [dict(term=voc[j], pos=int(X[yall == 1][:, j].sum()), neg=int(X[yall == 0][:, j].sum()),
                             chi2=float(sc[j])) for j in np.argsort(-sc)[:12]]
        out["pos_all"] = int(yall.sum())
    return out


def definition(c, ctrl):
    """第 3 節:定義的檢驗 (描述用,全年)。"""
    kw = c["text_clean"].str.lower().str.contains(T.POLICY_RE, regex=True).values
    days = c["day"].values
    R = {"n_kw": int(kw.sum())}
    for k in ("D1", "E5"):
        d = c.dropna(subset=[k, f"sigpre_{k}", f"sigseas_{k}"]).copy()
        d = market_cols(d, k)
        kwd, dd = kw[c.index.get_indexer(d.index)], d["day"].values
        # (1) 四種標準化方式的比較
        variants = []
        for nm, feats in (("不標準化 (固定門檻)", ()), ("只用時段波動 σ_seas", ("sigseas",)), ("只用當下波動 σ_pre", ("sigpre",)),
                          ("兩者都用 (本文)", ("sigpre", "sigseas"))):
            cc = ctrl.dropna(subset=[k, f"sigpre_{k}", f"sigseas_{k}"])
            tr, te = cc[cc["owner_month"] <= 6], cc[cc["owner_month"] >= 7]
            ex = te[k].values > qfit(tr, k, feats)(te)
            rates = [float(ex[(pd.qcut(te[f"{s}_{k}"], 5, labels=False) == j).values].mean())
                     for s in ("sigpre", "sigseas") for j in range(5)]
            Y = fold_labels(d, ctrl, k, feats)
            S = walk_scores(d, Y, {"m": dict(kind="market")}, d)
            t = S[S["month"].isin(TEST)]
            lo, hi = T.boot_ci(lambda i: T.auc(t["y"].values[i], t["m"].values[i]), t["day"].values, 1000)
            q = qfit(ctrl, k, feats)
            e = (d[k].values > q(d)).astype(float)
            f = qfit(ctrl, k, feats)
            variants.append(dict(name=nm, null_oos=float(ex.mean()), null_min=min(rates), null_max=max(rates),
                                 mkt_auc=T.auc(t["y"].values, t["m"].values), mkt_lo=lo, mkt_hi=hi,
                                 rate_all=float(e.mean()), rate_kw=float(e[kwd].mean()), rate_other=float(e[~kwd].mean()),
                                 coef=getattr(f, "coef", None), intercept=getattr(f, "intercept", None)))
        # (2) 本文定義在不同 α 下:貼文 vs 對照 vs 發文前
        rows = []
        for a in (0.10, 0.05, 0.025, 0.01):
            q = qfit(ctrl, k, tau=1 - a)
            e = (d[k].values > q(d)).astype(float)
            okp = d[[f"b12_{k}", f"b12_sigpre_{k}", f"b12_sigseas_{k}"]].notna().all(axis=1).values
            ep = (d[f"b12_{k}"].values > q(d, "b12_")).astype(float)
            r = dict(alpha=a)
            for nm, x, mk in (("all", e, np.ones(len(d), bool)), ("kw", e, kwd), ("other", e, ~kwd), ("pre", ep, okp),
                              ("pre_kw", ep, okp & kwd)):
                lo, hi = T.boot_ci(lambda i: x[i][mk[i]].mean() if mk[i].any() else np.nan, dd, 1000)
                r[nm] = dict(rate=float(x[mk].mean()), lo=lo, hi=hi, n=int(mk.sum()), k=int(x[mk].sum()))
            rows.append(r)
        R[k] = dict(variants=variants, alphas=rows, n=int(len(d)), n_kw=int(kwd.sum()), n_ctrl=int(len(ctrl.dropna(subset=[k]))),
                    med=dict(raw=float(d[k].median()), sigpre=float(d[f"sigpre_{k}"].median()),
                             sigseas=float(d[f"sigseas_{k}"].median())))
    return R


def main():
    allposts = T.add_token_columns(pd.read_parquet(OUT / "corpus_v3.parquet"))
    ctrl = pd.read_parquet(OUT / "controls_v3.parquet")
    c = allposts[allposts["labeled"]].copy()
    R = {"n_posts": int(len(allposts)), "n_in_session": int(allposts["in_session"].sum()), "n_iso": int(len(c)),
         "definition": definition(c, ctrl)}
    print("definition done", flush=True)
    for k in ("D1", "E5"):
        R[k] = run(c, ctrl, allposts, k)
        R[k]["sens"] = {str(tau): run(c, ctrl, allposts, k, tau=tau, full=False) for tau in (0.90, 0.975)}
        print(k, "done", flush=True)
    (OUT / "v3_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    D = R["definition"]
    for k in ("D1", "E5"):
        print("\n==", k, D[k]["n"], D[k]["n_kw"], D[k]["med"])
        for v in D[k]["variants"]:
            print(f"  {v['name']:20s} null {v['null_oos']:.3f} [{v['null_min']:.3f},{v['null_max']:.3f}] mktAUC {v['mkt_auc']:.3f} ({v['mkt_lo']:.2f}-{v['mkt_hi']:.2f}) all {v['rate_all']:.3f} kw {v['rate_kw']:.3f} other {v['rate_other']:.3f} coef {v['coef']} {v['intercept']}")
        for r in D[k]["alphas"]:
            print("  a", r["alpha"], {a: (round(r[a]["rate"], 3), round(r[a]["lo"], 3), round(r[a]["hi"], 3), r[a]["k"]) for a in ("all", "kw", "other", "pre", "pre_kw")})
        print("  test prev", round(R[k]["prevalence"], 3), "pos_all", R[k]["pos_all"])
        for nm, v in R[k]["models"].items():
            print(f"  {nm:20s} auc {v['auc']:.3f} ({v['auc_lo']:.2f}-{v['auc_hi']:.2f}) ap {v['ap']:.3f} ({v['ap_lo']:.2f}-{v['ap_hi']:.2f}) P {v['precision']:.2f} R {v['recall']:.2f} F1 {v['f1']:.2f} mcc {v['mcc']:.2f} flagged {v['flagged']} p1 {v['day_p1']:.2f}/{v['day_base']:.2f} ({v['day_days']})")
        print(" ", json.dumps(R[k]["sig"], ensure_ascii=False)); print(" ", R[k]["picks"]); print(" ", [(t["term"], t["pos"], t["neg"]) for t in R[k]["terms"]]); print(" ", R[k]["by_month"])
        for tau, r in R[k]["sens"].items():
            print("  sens", tau, r["models"]["邏輯斯迴歸"]["pos"], {nm: (round(v["auc"], 3), round(v["auc_lo"], 2), round(v["auc_hi"], 2)) for nm, v in r["models"].items()})


if __name__ == "__main__":
    main()
