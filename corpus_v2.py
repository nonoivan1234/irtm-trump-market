"""
IRTM Final Project v2 — 建立語料與標籤 (所有實驗共用)

輸出 out/corpus_v2.parquet:2025 年所有「有文字」的貼文,一列一篇
  P, day, month, text_clean, isolated, in_session, session
  r1/abn1/z1, r5/abn5/z5      (只有盤中貼文有;定義同 horizon_tx.py)
  cat, trade, new_action, china, n_countries   (語言模型標註;只有 809 篇盤中獨立貼文有)

用法: python corpus_v2.py
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

import build_dataset as B
import horizon_tx as H

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
HS = [1, 5]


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

    ev = posts[posts["has_text"]].copy()
    ev = ev[(ev["P"] >= "2025-01-02") & ~ev["P"].between(pd.Timestamp("2025-02-03"), pd.Timestamp("2025-02-06"))]
    ev = ev.drop_duplicates(subset=["text_clean", "P"]).reset_index(drop=True)
    R = H.horizon_returns(ev["P"].values, tx, seg)
    ev = pd.concat([ev, R[["seg"] + [f"r{h}" for h in HS]]], axis=1)
    ev["in_session"] = ev["seg"] >= 0
    ev["session"] = np.where(ev["in_session"], seg["first_session"].values[np.clip(ev["seg"].values, 0, None)], None)
    ev["day"] = ev["P"].dt.normalize()
    ev["month"] = ev["P"].dt.month

    sess_days = {s: np.array(sorted(seg[seg["first_session"] == s]["first_start"].dt.normalize().unique()))
                 for s in ("day", "night")}
    pa = {h: np.full(len(ev), np.nan) for h in HS}
    ps = {h: np.full(len(ev), np.nan) for h in HS}
    for i, e in ev[ev["in_session"]].iterrows():
        anchor = e["P"] - pd.Timedelta(hours=15) if e["session"] == "night" else e["P"]
        anchor_day = anchor.normalize()
        days = sess_days[e["session"]]
        k = np.searchsorted(days, np.datetime64(anchor_day), side="left")
        prev = days[max(0, k - H.N_PLACEBO):k]
        if len(prev) < 10:
            continue
        Ps = np.array([np.datetime64(pd.Timestamp(d) + (e["P"] - anchor_day)) for d in prev], dtype="datetime64[ns]")
        Rp = H.horizon_returns(Ps, tx, seg)
        for h in HS:
            x = Rp[f"r{h}"].dropna().values
            if len(x) >= 10:
                pa[h][i], ps[h][i] = np.median(np.abs(x)), np.std(x, ddof=1)
    for h in HS:
        ev[f"abn{h}"] = np.abs(ev[f"r{h}"]) / np.where(pa[h] > 0, pa[h], np.nan)
        ev[f"z{h}"] = ev[f"r{h}"] / np.where(ps[h] > 0, ps[h], np.nan)

    lab = pd.read_csv(OUT / "llm_labels.csv", dtype={"truth_id": str})
    lab = lab[lab["status"].isin(["ok", "read"])]
    lab["countries"] = lab["countries"].apply(
        lambda s: ast.literal_eval(s) if isinstance(s, str) and s.startswith("[") else [])
    lab["china"] = lab["countries"].apply(lambda c: "china" in c)
    lab["n_countries"] = lab["countries"].apply(len)
    ev["truth_id"] = ev["truth_id"].astype(str)
    ev = ev.merge(lab[["truth_id", "cat", "trade", "new_action", "china", "n_countries"]], on="truth_id", how="left")
    ev["labeled"] = ev["cat"].notna()
    keep = ["truth_id", "P", "day", "month", "text_clean", "post_type", "isolated", "in_session", "session",
            *[f"{k}{h}" for h in HS for k in ("r", "abn", "z")], "labeled", "cat", "trade", "new_action", "china",
            "n_countries"]
    ev[keep].to_parquet(OUT / "corpus_v2.parquet", index=False)
    print("全部有文字貼文:", len(ev))
    print("盤中:", int(ev["in_session"].sum()), " 盤中且獨立:", int((ev["in_session"] & ev["isolated"]).sum()),
          " 有語言模型標註:", int(ev["labeled"].sum()))
    for h in HS:
        print(f"abn{h} 有值:", int(ev[f"abn{h}"].notna().sum()),
              " 其中獨立:", int((ev[f"abn{h}"].notna() & ev["isolated"]).sum()))
    print(ev.groupby("month").agg(n=("P", "size"), insess=("in_session", "sum"),
                                  iso=("isolated", "sum"), lab=("labeled", "sum")))


if __name__ == "__main__":
    main()
