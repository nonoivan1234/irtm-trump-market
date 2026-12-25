"""
「影響市場」的定義 (z 分數版)。輸出 out/corpus_v4.parquet、out/controls_v4.parquet

  r_h(T)   = c(T+1+h) / c(T) − 1                 h = 1、5 分鐘 (一般報酬,單位 bp)
  σ_h(T)   = r_h 在前 20 個交易日、同盤別、同一時鐘時刻的均方根
  z_h(T)   = r_h(T) / σ_h(T);|z| > 2 → 影響市場
對照時點 = 每篇貼文在前 20 個交易日、同盤別、同一時鐘時刻的時點 (它們自己的 σ 也用各自之前的 20 天)。
另存發文前 60 分鐘的均方根 sigpre (只給「市場狀態」基準與穩健性檢查用)。

用法: python labels_v4.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import horizon_tx as H
import labels_v3 as L

L.STATS = ("R1", "R5")
OUT = L.OUT
m = L.m


class Px(L.Px):
    def raw(self, T):
        s0 = H.seg_of(self.first, self.last, T)
        base, bseg = H.asof_close(self.ends, self.close, self.segs, T)
        ok = (s0 >= 0) & (bseg == s0) & (T + m(6) <= self.last[np.clip(s0, 0, None)])
        r = {f"R{h}": (H.asof_close(self.ends, self.close, self.segs, T + m(1 + h))[0] / base - 1) * 1e4 for h in (1, 5)}
        return {k: np.where(ok, v, np.nan) for k, v in r.items()}


def main():
    px = Px()
    c = pd.read_parquet(OUT / "corpus_v2.parquet")
    P = c["P"].values.astype("datetime64[ns]")
    c = pd.concat([c, px.features(P)], axis=1)
    c = pd.concat([c, px.features(P - m(12)).add_prefix("b12_")], axis=1)
    c.to_parquet(OUT / "corpus_v4.parquet", index=False)
    lab = c[c["labeled"]]
    ct, own = px.controls(lab["P"].values.astype("datetime64[ns]"))
    ctrl = px.features(ct)
    ctrl.insert(0, "T", ct)
    ctrl.insert(1, "owner_month", lab["month"].values[own])
    ctrl.to_parquet(OUT / "controls_v4.parquet", index=False)
    for k in L.STATS:
        print(k, "posts valid", int(lab[[k, f"sigseas_{k}"]].notna().all(axis=1).sum()),
              "controls valid", int(ctrl[[k, f"sigseas_{k}"]].notna().all(axis=1).sum()))


if __name__ == "__main__":
    main()
