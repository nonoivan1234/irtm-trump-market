"""
IRTM Final Project — 反應時間長度 (horizon) 掃描:川普貼文後台指期 1–60 分鐘

假設:貼文有資訊,但市場在幾分鐘內就消化完,30 分鐘的報酬已被雜訊淹沒。

設計
* 只用「盤中」發文、且有文字的貼文。另外只保留「獨立貼文」:前 30 分鐘內沒有其他貼文
  (有文字或沒文字都算),避免連發時同一段價格被重複計算、也避免前一篇的反應混進來。
* 價格一律 as-of:c(t) = 結束時刻 ≤ t 的最後一根 1 分 K 的 close。
  貼文時間只精確到分鐘 P (真實時刻 ∈ [P, P+1)),所以
      base = c(P)            (保證在發文前)
      r_h  = log c(P+1+h) − log c(P)    h ∈ {1,2,3,5,10,15,30,60}
  P+1+h 必須還在同一個交易段內,否則該 horizon 不計。
* 安慰劑 (placebo):同一個時鐘時刻、前 20 個交易日 (同盤別) 的 r_h,
  用來去除日內季節性與當時的波動水準:
      abn_h = |r_h| / median(|r_h placebo|)        (> 1 = 比平常同時段波動大)
      zdir_h = r_h / std(r_h placebo)
* 1) 幅度:log(abn_h) 的平均,交易日 block bootstrap 95% CI;並列出排除 4/2–4/15 的版本。
  2) 方向:zdir_h 的符號 (up/down) 用 TF-IDF + Linear SVM 預測,逐月 walk-forward
     (至少 3 個月訓練),正確率與交易日 block bootstrap CI。

用法: python horizon_tx.py
輸出: out/horizon_tx_results.md、horizon_tx_events.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import build_dataset as B  # noqa: E402

OUT = ROOT / "out"
HORIZONS = [1, 2, 3, 5, 10, 15, 30, 60]
N_PLACEBO = 20
CRASH = (pd.Timestamp("2025-04-02"), pd.Timestamp("2025-04-15"))
SEED = 0
TOKEN = r"(?u)\b[a-zA-Z][a-zA-Z']+\b"
POLICY = (r"\b(?:tariffs?|trade|reciprocal|imports?|exports?|duties|china|chinese|xi|canada|mexico|"
          r"eu|european union|japan|deal)\b")


def asof_close(ends: np.ndarray, close: np.ndarray, segs: np.ndarray, t: np.ndarray):
    i = np.searchsorted(ends, t, side="right") - 1
    ok = i >= 0
    px = np.full(len(t), np.nan)
    sg = np.full(len(t), -1)
    px[ok], sg[ok] = close[i[ok]], segs[i[ok]]
    return px, sg


def seg_of(tx_first: np.ndarray, tx_last: np.ndarray, t: np.ndarray) -> np.ndarray:
    """t 落在哪個交易段 (first_start <= t < last_end),不在任何段內 → -1。"""
    j = np.searchsorted(tx_first, t, side="right") - 1
    ok = (j >= 0) & (t < tx_last[np.clip(j, 0, None)])
    return np.where(ok, j, -1)


def horizon_returns(P: np.ndarray, tx: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    ends, close, segs = tx["end"].values, tx["close"].values, tx["seg"].values
    first, last = seg["first_start"].values, seg["last_end"].values
    s0 = seg_of(first, last, P)
    base, bseg = asof_close(ends, close, segs, P)
    out = {"seg": s0}
    for h in HORIZONS:
        t = P + np.timedelta64(1 + h, "m")
        px, _ = asof_close(ends, close, segs, t)
        valid = (s0 >= 0) & (bseg == s0) & (t <= last[np.clip(s0, 0, None)])
        out[f"r{h}"] = np.where(valid, np.log(px / base), np.nan)
    return pd.DataFrame(out)


def main() -> None:
    tx = B.load_tx()
    seg = B.segment_table(tx)

    posts = pd.read_parquet(ROOT / "data" / "posts_2025_raw.parquet")
    t = pd.to_datetime(posts["created_at_utc"], utc=True)
    posts["P"] = t.dt.tz_convert(B.TZ_LOCAL).dt.tz_localize(None).dt.floor("min")
    posts = posts.sort_values("P").reset_index(drop=True)
    clean = (posts["content_text"].fillna("").str.replace(r"https?://\S+", " ", regex=True)
             .str.replace(r"^\s*RT[:\s]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip())
    posts["text_clean"] = clean
    posts["has_text"] = clean.str.count(r"[A-Za-z]{2,}") >= 3
    gap_prev = posts["P"].diff()
    posts["isolated"] = gap_prev.isna() | (gap_prev >= pd.Timedelta(minutes=30))

    ev = posts[posts["has_text"] & posts["isolated"]].copy()
    ev = ev[(ev["P"] >= "2025-01-02") & ~ev["P"].between(pd.Timestamp("2025-02-03"), pd.Timestamp("2025-02-06"))]
    R = horizon_returns(ev["P"].values, tx, seg)
    ev = pd.concat([ev.reset_index(drop=True), R], axis=1)
    ev = ev[ev["seg"] >= 0].reset_index(drop=True)          # 盤中發文
    ev["session"] = seg["first_session"].values[ev["seg"].values]
    ev["day"] = ev["P"].dt.normalize()

    # placebo:同時刻、前 N_PLACEBO 個「同盤別有開盤」的日子
    sess_days = {s: np.array(sorted(seg[seg["first_session"] == s]["first_start"].dt.normalize().unique()))
                 for s in ("day", "night")}
    placebo_abs = {h: [] for h in HORIZONS}
    placebo_sd = {h: [] for h in HORIZONS}
    for _, e in ev.iterrows():
        # 夜盤跨午夜:以「夜盤開盤日」為基準往回找
        anchor = e["P"] - pd.Timedelta(hours=15) if e["session"] == "night" else e["P"]
        anchor_day = anchor.normalize()
        days = sess_days[e["session"]]
        k = np.searchsorted(days, np.datetime64(anchor_day), side="left")
        prev = days[max(0, k - N_PLACEBO):k]
        Ps = np.array([np.datetime64(pd.Timestamp(d) + (e["P"] - anchor_day)) for d in prev], dtype="datetime64[ns]")
        if len(Ps) < 10:
            for h in HORIZONS:
                placebo_abs[h].append(np.nan); placebo_sd[h].append(np.nan)
            continue
        Rp = horizon_returns(Ps, tx, seg)
        for h in HORIZONS:
            x = Rp[f"r{h}"].dropna().values
            placebo_abs[h].append(np.median(np.abs(x)) if len(x) >= 10 else np.nan)
            placebo_sd[h].append(np.std(x, ddof=1) if len(x) >= 10 else np.nan)
    for h in HORIZONS:
        pa, ps = np.array(placebo_abs[h]), np.array(placebo_sd[h])
        ev[f"abn{h}"] = np.abs(ev[f"r{h}"]) / np.where(pa > 0, pa, np.nan)
        ev[f"z{h}"] = ev[f"r{h}"] / np.where(ps > 0, ps, np.nan)

    OUT.mkdir(exist_ok=True)
    ev.drop(columns=["content_text"]).to_parquet(OUT / "horizon_tx_events.parquet", index=False)

    rng = np.random.default_rng(SEED)

    def day_boot(x: pd.Series, days: pd.Series, n=2000):
        df = pd.DataFrame({"x": x.values, "d": days.values}).dropna()
        g = df.groupby("d")["x"].agg(["sum", "count"])
        s, c = g["sum"].values, g["count"].values
        bs = []
        for _ in range(n):
            i = rng.integers(0, len(g), len(g))
            bs.append(s[i].sum() / c[i].sum())
        return df["x"].mean(), *np.percentile(bs, [2.5, 97.5]), len(df)

    L = ["# 反應時間長度掃描:川普貼文 → 台指期 (TXFR1) 1–60 分鐘", "",
         f"盤中、有文字、獨立 (前 30 分鐘無其他貼文) 的貼文:{len(ev)} 篇 "
         f"(日盤 {int((ev['session'] == 'day').sum())} / 夜盤 {int((ev['session'] == 'night').sum())});"
         f"安慰劑 = 同時刻前 {N_PLACEBO} 個交易日", "",
         "## 1. 幅度:|r_h| 超過「同時段安慰劑 |r| 中位數」的比例", "",
         "完全沒效果時期望值 = 50%。> 50% 代表貼文後的波動比平常同時段大。95% CI 為交易日 block bootstrap。", "",
         "| horizon | n | 全部:超過比例 | 95% CI | 排除 4/2–4/15 | 95% CI | |r|/安慰劑中位數 的中位數 |",
         "|---|---|---|---|---|---|---|"]
    nc = ~ev["P"].between(*CRASH)
    for h in HORIZONS:
        ex = (ev[f"abn{h}"] > 1).astype(float).where(ev[f"abn{h}"].notna())
        m, lo, hi, n = day_boot(ex, ev["day"])
        m2, lo2, hi2, _ = day_boot(ex[nc], ev.loc[nc, "day"])
        L.append(f"| {h} 分 | {n} | {m:.1%} | {lo:.1%} ~ {hi:.1%} | {m2:.1%} | {lo2:.1%} ~ {hi2:.1%} | "
                 f"{ev[f'abn{h}'].median():.2f}x |")

    L += ["", "## 2. 方向:TF-IDF SVM 預測 sign(z_h),逐月 walk-forward", "",
          "| horizon | 樣本外 n | SVM 正確率 | 95% CI | 多數類別 |", "|---|---|---|---|---|"]
    ev["month"] = ev["P"].dt.to_period("M")
    months = sorted(ev["month"].unique())
    for h in HORIZONS:
        d = ev[ev[f"z{h}"].notna() & (ev[f"z{h}"] != 0)].copy()
        d["y"] = np.where(d[f"z{h}"] > 0, "up", "down")
        preds, ys, days_, maj_hits = [], [], [], []
        for i, mth in enumerate(months):
            if i < 3:
                continue
            tr, te = d[d["month"] < mth], d[d["month"] == mth]
            if len(te) == 0 or tr["y"].nunique() < 2:
                continue
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, token_pattern=TOKEN)
            m = LinearSVC(C=0.1, class_weight="balanced", random_state=SEED, max_iter=20000).fit(
                vec.fit_transform(tr["text_clean"]), tr["y"])
            preds += list(m.predict(vec.transform(te["text_clean"])))
            ys += list(te["y"]); days_ += list(te["day"])
            maj_hits += list(te["y"] == tr["y"].value_counts().idxmax())
        hit = pd.Series(np.array(preds) == np.array(ys), dtype=float)
        acc, lo, hi, n = day_boot(hit, pd.Series(days_))
        L.append(f"| {h} 分 | {n} | {acc:.3f} | {lo:.3f} ~ {hi:.3f} | {np.mean(maj_hits):.3f} |")

    # 3) 政策貼文 vs 其他:幅度
    pol = ev["text_clean"].str.lower().str.contains(POLICY, regex=True)
    ev["policy"] = pol
    L += ["", "## 3. 政策貼文 (關稅/貿易/主要貿易對手) vs 其他:超過同時段安慰劑中位數的比例", "",
          f"政策貼文 {int(pol.sum())} 篇,其他 {int((~pol).sum())} 篇。關鍵字:`{POLICY}`", "",
          "| horizon | 政策 | 95% CI | 其他 | 95% CI | 政策落在最大 10% 的比例 | 其他 |", "|---|---|---|---|---|---|---|"]
    for h in HORIZONS:
        a = ev[f"abn{h}"]
        ex = (a > 1).astype(float).where(a.notna())
        top = (a > a.quantile(0.9)).astype(float).where(a.notna())
        m1, l1, h1, _ = day_boot(ex[pol], ev.loc[pol, "day"])
        m0, l0, h0, _ = day_boot(ex[~pol], ev.loc[~pol, "day"])
        L.append(f"| {h} 分 | {m1:.1%} | {l1:.1%} ~ {h1:.1%} | {m0:.1%} | {l0:.1%} ~ {h0:.1%} | "
                 f"{top[pol].mean():.1%} | {top[~pol].mean():.1%} |")

    # 4) 排序任務:這篇貼文之後 h 分鐘的異常波動會不會落在最大 10%?
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    L += ["", "## 4. 排序任務:預測「這篇貼文之後 h 分鐘的波動會落在全部貼文的最大 10%」(逐月 walk-forward)", "",
          "TF-IDF (1–2 gram) + Logistic Regression;門檻 (前 10%) 只用訓練期決定。"
          "AUC / AP 的 95% CI 為交易日 block bootstrap。關鍵字基準 = 是否命中上面的政策關鍵字。", "",
          "| horizon | 樣本外 n | 正例 | 正例比例 | TF-IDF AUC | 95% CI | TF-IDF AP | 95% CI | 關鍵字 AUC | 關鍵字 AP | "
          "排除 4/2–4/15:TF-IDF AUC |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    rank_rows = []
    for h in HORIZONS:
        d = ev[ev[f"abn{h}"].notna()].copy()
        sc, ys, kw, dd, crash = [], [], [], [], []
        for i, mth in enumerate(months):
            if i < 3:
                continue
            tr, te = d[d["month"] < mth], d[d["month"] == mth]
            thr = tr[f"abn{h}"].quantile(0.9)
            ytr, yte = (tr[f"abn{h}"] > thr).astype(int), (te[f"abn{h}"] > thr).astype(int)
            if ytr.sum() < 3 or len(te) == 0:
                continue
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, token_pattern=TOKEN)
            lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(
                vec.fit_transform(tr["text_clean"]), ytr)
            sc += list(lr.predict_proba(vec.transform(te["text_clean"]))[:, 1])
            ys += list(yte); kw += list(te["policy"].astype(float)); dd += list(te["day"])
            crash += list(te["P"].between(*CRASH))
        sc, ys, kw, dd, crash = map(np.asarray, (sc, ys, kw, dd, crash))
        uniq = np.unique(dd)
        by = {u: np.flatnonzero(dd == u) for u in uniq}
        aucs, aps = [], []
        for _ in range(2000):
            idx = np.concatenate([by[u] for u in rng.choice(uniq, len(uniq))])
            if ys[idx].sum() == 0 or ys[idx].sum() == len(idx):
                continue
            aucs.append(roc_auc_score(ys[idx], sc[idx])); aps.append(average_precision_score(ys[idx], sc[idx]))
        auc, ap = roc_auc_score(ys, sc), average_precision_score(ys, sc)
        nc_ = ~crash
        auc_nc = roc_auc_score(ys[nc_], sc[nc_]) if 0 < ys[nc_].sum() < nc_.sum() else np.nan
        (alo, ahi), (plo, phi) = np.percentile(aucs, [2.5, 97.5]), np.percentile(aps, [2.5, 97.5])
        L.append(f"| {h} 分 | {len(ys)} | {int(ys.sum())} | {ys.mean():.3f} | {auc:.3f} | {alo:.3f} ~ {ahi:.3f} | "
                 f"{ap:.3f} | {plo:.3f} ~ {phi:.3f} | {roc_auc_score(ys, kw):.3f} | "
                 f"{average_precision_score(ys, kw):.3f} | {auc_nc:.3f} |")
        rank_rows.append({"h": h, "auc": auc, "ap": ap, "base": ys.mean()})

    # 參考:最大反應的幾篇
    top = ev.assign(a=ev["abn5"]).sort_values("a", ascending=False).head(8)
    L += ["", "## 5 分鐘異常波動最大的 8 篇", "",
          "| 發文 (台北) | 盤別 | r5 (bp) | r30 (bp) | abn5 | 內容 (前 100 字) |", "|---|---|---|---|---|---|"]
    for _, e in top.iterrows():
        L.append(f"| {e['P']} | {e['session']} | {e['r5'] * 1e4:+.0f} | {e['r30'] * 1e4:+.0f} | "
                 f"{e['abn5']:.1f} | {e['text_clean'][:100].replace('|', '/')} |")

    (OUT / "horizon_tx_results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
