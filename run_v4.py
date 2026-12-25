"""
論文實驗 (z 分數定義)。標籤:|z_h| > 2,z_h = r_h / σ_h,σ_h = 前 20 個交易日同一時刻 r_h 的均方根。h = 1、5。
切分:逐月滾動,測試月 4..12;驗證 = 3..M−1 月的樣本外分數 (選超參數、定判定門檻)。
輸出 out/v4_results.json、out/v4_scores_R*.parquet        用法: python run_v4.py
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

import run_v3 as V
import tmlib as T

warnings.filterwarnings("ignore")
OUT, TEST, FAM, FIXED = V.OUT, V.TEST, V.FAM, V.FIXED
THR = 2.0
LR, KW, MK, LM = "邏輯斯迴歸", "關鍵字規則", "市場狀態", "邏輯斯迴歸 + 市場狀態"
FAM = {**FAM, LM: [dict(V.BASE, kind="text+market", clf="LR", hp=c) for c in (0.1, 1.0, 10.0)]}


def prep(c, k):
    d = c.dropna(subset=[k, f"sigseas_{k}"]).copy()
    d["z"] = d[k] / d[f"sigseas_{k}"]
    d["zpre"] = d[f"b12_{k}"] / d[f"b12_sigseas_{k}"]
    sp = d[f"sigpre_{k}"].fillna(d[f"sigseas_{k}"])
    d["mk_seas"], d["mk_sig"] = np.log(d[f"sigseas_{k}"]), np.log(sp)
    d["mk_pre"] = np.log1p(d[f"b12_{k}"].abs().fillna(d[f"b12_{k}"].abs().median()))
    d["mk_night"] = (d["session"] == "night").astype(float)
    T.MARKET_COLS = ["mk_sig", "mk_seas", "mk_pre", "mk_night"]
    return d


def evaluate(d, y, allposts, full=True, tag=None):
    Y = {m: pd.Series(y, index=d.index) for m in range(3, 13)}
    fams = FAM if full else {LR: FAM[LR], LM: FAM[LM]}
    fixed = FIXED if full else {KW: FIXED[KW], MK: FIXED[MK]}
    cfgs = {**{f"{f}|{i}": cf for f, L in fams.items() for i, cf in enumerate(L)}, **fixed}
    S = V.walk_scores(d, Y, cfgs, allposts)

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
    yy, days = te["y"].values, te["day"].values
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
        r = dict(n=int(len(yy)), pos=int(yy.sum()), auc=T.auc(yy, s), ap=T.avg_prec(yy, s), **T.prf(yy, flag), flagged=int(flag.sum()))
        r["auc_lo"], r["auc_hi"] = T.boot_ci(lambda i: T.auc(yy[i], s[i]), days, 1000)
        r["ap_lo"], r["ap_hi"] = T.boot_ci(lambda i: T.avg_prec(yy[i], s[i]), days, 1000)
        r.update({f"day_{a}": b for a, b in T.per_day(yy, s, days).items()})
        res[nm] = r
    sig = {}
    for a in [f for f in (LR, "線性 SVM", LM) if f in final]:
        sig[a] = {}
        for b in (KW, MK):
            sa, sb = final[a][0], final[b][0]
            sig[a][b] = dict(auc=T.paired_p(lambda i: T.auc(yy[i], sa[i]), lambda i: T.auc(yy[i], sb[i]), days, 2000))
            sig[a][b + "_rev"] = dict(auc=T.paired_p(lambda i: T.auc(yy[i], sb[i]), lambda i: T.auc(yy[i], sa[i]), days, 2000))
        sig[a]["隨機"] = dict(auc=float(max(np.mean([T.auc(yy[i], final[a][0][i]) <= 0.5 for i in T.day_boot(days, 2000)]), 1 / 2000)))
    if tag:
        pd.DataFrame({"idx": te["idx"].values, "month": te["month"].values, "day": days, "y": yy,
                      **{nm: v[0] for nm, v in final.items()}}).to_parquet(OUT / f"v4_scores_{tag}.parquet", index=False)
    by_month = [dict(month=int(mth), n=int((te["month"] == mth).sum()), pos=int(te.loc[te["month"] == mth, "y"].sum()),
                     n_train=int((d["month"] < mth).sum()), pos_train=int(y[(d["month"] < mth).values].sum())) for mth in TEST]
    return dict(models=res, sig=sig, picks=picks, by_month=by_month, prevalence=float(yy.mean()), n_all=int(len(d)), pos_all=int(y.sum()))


def definition(d, cc, k):
    kw = d["text_clean"].str.lower().str.contains(T.POLICY_RE, regex=True).values
    days = d["day"].values
    zc = (cc[k] / cc[f"sigseas_{k}"]).abs().values
    z, zp = d["z"].abs().values, d["zpre"].abs().values
    okp = np.isfinite(zp)
    R = dict(n=int(len(d)), n_kw=int(kw.sum()), n_ctrl=int(len(cc)), med_sigma=float(d[f"sigseas_{k}"].median()),
             med_abs_r=float(d[k].abs().median()))
    rows = []
    for t in (1.5, 2.0, 2.5, 3.0):
        r = dict(thr=t, ctrl=float((zc > t).mean()), normal=float(2 * (1 - __import__("scipy.stats").stats.norm.cdf(t))))
        for nm, x, mk in (("all", z, np.ones(len(d), bool)), ("kw", z, kw), ("other", z, ~kw), ("pre", zp, okp)):
            e = (x > t).astype(float)
            lo, hi = T.boot_ci(lambda i: e[i][mk[i]].mean() if mk[i].any() else np.nan, days, 1000)
            r[nm] = dict(rate=float(e[mk].mean()), lo=lo, hi=hi, n=int(mk.sum()), k=int(e[mk].sum()))
        rows.append(r)
    R["thr"] = rows
    grid = np.round(np.arange(0, 6.01, 0.1), 2)
    R["curve"] = dict(x=grid.tolist(), ctrl=[float((zc > g).mean()) for g in grid], kw=[float((z[kw] > g).mean()) for g in grid],
                      other=[float((z[~kw] > g).mean()) for g in grid])
    ex = zc > THR
    R["null_by_seas"] = [float(ex[(pd.qcut(cc[f"sigseas_{k}"], 5, labels=False) == j).values].mean()) for j in range(5)]
    okc = cc[f"sigpre_{k}"].notna().values
    q = pd.qcut(cc.loc[okc, f"sigpre_{k}"] / cc.loc[okc, f"sigseas_{k}"], 5, labels=False).values
    R["null_by_ratio"] = [float(ex[okc][q == j].mean()) for j in range(5)]
    R["null_by_session"] = {s: float(ex[(cc["sess"] == s).values].mean()) for s in ("day", "night")}
    return R


def main():
    allposts = T.add_token_columns(pd.read_parquet(OUT / "corpus_v4.parquet"))
    ctrl = pd.read_parquet(OUT / "controls_v4.parquet")
    hour = pd.to_datetime(ctrl["T"]).dt.hour
    ctrl["sess"] = np.where((hour >= 8) & (hour < 14), "day", "night")
    c = allposts[allposts["labeled"]].copy()
    R = {"n_posts": int(len(allposts)), "n_in_session": int(allposts["in_session"].sum()), "n_iso": int(len(c))}
    for k in ("R1", "R5"):
        d = prep(c, k)
        cc = ctrl.dropna(subset=[k, f"sigseas_{k}"])
        y = (d["z"].abs() > THR).astype(int).values
        R[k] = evaluate(d, y, allposts, True, k)
        R[k]["definition"] = definition(d, cc, k)
        # 可解讀的詞
        v = T.vectorizer("binary", (1, 2), 3)
        X = v.fit_transform(d["tok_stop"]); voc = np.array(v.get_feature_names_out())
        sc = T.fs_scores(X, y, "chi2")
        r1, r0 = np.asarray(X[y == 1].mean(0)).ravel(), np.asarray(X[y == 0].mean(0)).ravel()
        sc[r1 <= r0] = -1
        R[k]["terms"] = [dict(term=voc[j], pos=int(X[y == 1][:, j].sum()), neg=int(X[y == 0][:, j].sum())) for j in np.argsort(-sc)[:10]]
        # 穩健性:門檻 2.5;合併 σ
        R[k]["sens"] = {}
        y25 = (d["z"].abs() > 2.5).astype(int).values
        R[k]["sens"]["thr2.5"] = evaluate(d, y25, allposts, False)
        dp = d[d[f"sigpre_{k}"].notna()].copy()
        zp = dp[k].abs() / np.sqrt((dp[f"sigpre_{k}"] ** 2 + dp[f"sigseas_{k}"] ** 2) / 2)
        R[k]["sens"]["pooled"] = evaluate(dp, (zp > THR).astype(int).values, allposts, False)
        cp = cc[cc[f"sigpre_{k}"].notna()]
        R[k]["sens"]["pooled"]["ctrl"] = float((cp[k].abs() / np.sqrt((cp[f"sigpre_{k}"] ** 2 + cp[f"sigseas_{k}"] ** 2) / 2) > THR).mean())
        print(k, "done", flush=True)
    (OUT / "v4_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for k in ("R1", "R5"):
        D = R[k]["definition"]
        print("\n==", k, {a: D[a] for a in ("n", "n_kw", "n_ctrl", "med_sigma", "med_abs_r")})
        print("  null by seas", np.round(D["null_by_seas"], 3), "by pre/seas ratio", np.round(D["null_by_ratio"], 3), D["null_by_session"])
        for r in D["thr"]:
            print("  thr", r["thr"], "ctrl", round(r["ctrl"], 3), "normal", round(r["normal"], 3), {a: (round(r[a]["rate"], 3), round(r[a]["lo"], 3), round(r[a]["hi"], 3), r[a]["k"]) for a in ("all", "kw", "other", "pre")})
        print("  prev", round(R[k]["prevalence"], 3), "pos_all", R[k]["pos_all"])
        for nm, v in R[k]["models"].items():
            print(f"  {nm:20s} auc {v['auc']:.3f} ({v['auc_lo']:.2f}-{v['auc_hi']:.2f}) ap {v['ap']:.3f} P {v['precision']:.2f} R {v['recall']:.2f} F1 {v['f1']:.2f} mcc {v['mcc']:.2f} flagged {v['flagged']} p1 {v['day_p1']:.2f}/{v['day_base']:.2f} ({v['day_days']})")
        print(" ", json.dumps(R[k]["sig"], ensure_ascii=False)); print(" ", [(t["term"], t["pos"], t["neg"]) for t in R[k]["terms"]]); print(" ", R[k]["by_month"])
        for nm, r in R[k]["sens"].items():
            print("  sens", nm, r["n_all"], r["pos_all"], r.get("ctrl"), {a: (round(v["auc"], 3), round(v["auc_lo"], 2), round(v["auc_hi"], 2)) for a, v in r["models"].items()})


if __name__ == "__main__":
    main()
