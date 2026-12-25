"""
「影響市場」的定義 (論文第 3 節)。輸出 out/corpus_v3.parquet、out/controls_v3.parquet

對任一時點 T:
  D1(T) = |log c(T+2) − log c(T)|                           發文後 1 分鐘的淨位移
  E5(T) = max_{t=1..5} |log c(T+1+t) − log c(T)|            發文後 5 分鐘內的最大偏離
  σ_pre(T)  = 同一統計量在 T 之前 60 個視窗 (全部在 T 之前結束) 的均方根      → 當下的波動
  σ_seas(T) = 同一統計量在前 20 個交易日、同盤別、同一時鐘時刻的均方根       → 這個時段平常的波動
對照時點 = 每篇貼文在前 20 個交易日、同盤別、同一時鐘時刻的時點 (沒有該貼文)。
「沒有貼文時的第 95 百分位」Q95(T) = β0 + β1 σ_pre(T) + β2 σ_seas(T),由對照時點做線性分位數迴歸估計 (run_v3.py)。
統計量 > Q95 → 影響市場。

用法: python labels_v3.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import build_dataset as B
import horizon_tx as H

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
STATS = ("D1", "E5")
NPRE, GAP, NCTRL = 60, 6, 20
m = lambda k: np.timedelta64(k, "m")  # noqa: E731
BP = 1e4


class Px:
    def __init__(self):
        self.tx = B.load_tx()
        seg = B.segment_table(self.tx)
        self.seg = seg
        self.ends, self.close, self.segs = self.tx["end"].values, self.tx["close"].values, self.tx["seg"].values
        self.first, self.last = seg["first_start"].values, seg["last_end"].values
        self.sess = seg["first_session"].values
        self.sess_days = {s: np.array(sorted(seg[seg["first_session"] == s]["first_start"].dt.normalize().unique()))
                          for s in ("day", "night")}

    def raw(self, T: np.ndarray) -> dict:
        """D1、E5 (單位 bp);視窗 [T, T+6] 必須整段在同一個盤內,否則 NaN。"""
        s0 = H.seg_of(self.first, self.last, T)
        base, bseg = H.asof_close(self.ends, self.close, self.segs, T)
        ok = (s0 >= 0) & (bseg == s0) & (T + m(6) <= self.last[np.clip(s0, 0, None)])
        dev = np.column_stack([np.abs(np.log(H.asof_close(self.ends, self.close, self.segs, T + m(1 + t))[0] / base))
                               for t in range(1, 6)]) * BP
        return {"D1": np.where(ok, dev[:, 0], np.nan), "E5": np.where(ok, dev.max(1), np.nan)}

    def controls(self, T: np.ndarray):
        """每個時點在前 20 個交易日、同盤別、同一時鐘時刻的時點。回傳 (時點, 所屬索引)。"""
        s0 = H.seg_of(self.first, self.last, T)
        times, owner = [], []
        for i, (t, s) in enumerate(zip(pd.DatetimeIndex(T), s0)):
            if s < 0:
                continue
            sess = self.sess[s]
            anchor = t - pd.Timedelta(hours=15) if sess == "night" else t
            ad = anchor.normalize()
            days = self.sess_days[sess]
            k = np.searchsorted(days, np.datetime64(ad), side="left")
            for d in days[max(0, k - NCTRL):k]:
                times.append(np.datetime64(pd.Timestamp(d) + (t - ad)))
                owner.append(i)
        return np.array(times, dtype="datetime64[ns]"), np.array(owner, dtype=int)

    def features(self, T: np.ndarray) -> pd.DataFrame:
        T = np.asarray(T, dtype="datetime64[ns]")
        r = self.raw(T)
        pre = (T[:, None] - m(GAP) - np.arange(NPRE)[None, :] * m(1)).ravel()
        rp = self.raw(pre)
        ct, own = self.controls(T)
        rc = self.raw(ct)
        out = {}
        for k in STATS:
            x = rp[k].reshape(len(T), NPRE)
            n = np.isfinite(x).sum(1)
            with np.errstate(invalid="ignore"):
                sig = np.sqrt(np.nansum(x ** 2, axis=1) / np.maximum(n, 1))
            g = pd.DataFrame({"o": own, "x": rc[k]}).dropna().groupby("o")["x"]
            seas = np.sqrt(g.apply(lambda v: (v ** 2).mean())).where(g.size() >= 10)
            out[k] = r[k]
            out[f"sigpre_{k}"] = np.where((n >= 30) & (sig > 0), sig, np.nan)
            out[f"sigseas_{k}"] = seas.reindex(range(len(T))).values
        return pd.DataFrame(out)


def main() -> None:
    px = Px()
    c = pd.read_parquet(OUT / "corpus_v2.parquet")
    P = c["P"].values.astype("datetime64[ns]")
    c = pd.concat([c, px.features(P)], axis=1)
    c = pd.concat([c, px.features(P - m(12)).add_prefix("b12_")], axis=1)      # 發文前 12 分鐘的同一組量
    c.to_parquet(OUT / "corpus_v3.parquet", index=False)

    lab = c[c["labeled"]]
    ct, own = px.controls(lab["P"].values.astype("datetime64[ns]"))
    ctrl = px.features(ct)
    ctrl.insert(0, "T", ct)
    ctrl.insert(1, "owner_month", lab["month"].values[own])
    ctrl.insert(2, "owner_id", lab["truth_id"].values[own])
    ctrl.to_parquet(OUT / "controls_v3.parquet", index=False)
    print("posts", len(c), "labeled", len(lab), "controls", len(ctrl))
    for k in STATS:
        print(k, "events valid", int(lab[[k, f"sigpre_{k}", f"sigseas_{k}"]].notna().all(axis=1).sum()),
              "controls valid", int(ctrl[[k, f"sigpre_{k}", f"sigseas_{k}"]].notna().all(axis=1).sum()))


if __name__ == "__main__":
    main()
