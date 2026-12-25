"""論文用圖 (z 分數定義):fig1_groundtruth.pdf、fig2_split.pdf、fig3_results.pdf。輸入 out/v4_results.json。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from make_figures import BLUE, DARK, GREY, ORANGE, W, style  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
FIG = OUT / "paper_figures"
FIG.mkdir(exist_ok=True)
R = json.loads((OUT / "v4_results.json").read_text(encoding="utf-8"))
LIGHT = "#9ecae1"


def fig_gt():
    import pandas as pd
    ctrl = pd.read_parquet(OUT / "controls_v4.parquet").dropna(subset=["R1", "sigseas_R1"])
    z = (ctrl["R1"] / ctrl["sigseas_R1"]).clip(-5, 5).values
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.8), width_ratios=[1.15, 1])
    bins = np.arange(-5, 5.01, 0.25)
    h, _ = np.histogram(z, bins=bins)
    h = h / len(z)
    mid = (bins[:-1] + bins[1:]) / 2
    tail = np.abs(mid) > 2
    a.bar(mid[~tail], h[~tail], width=0.25, color="#c8c8c8", lw=0)
    a.bar(mid[tail], h[tail], width=0.25, color=ORANGE, lw=0)
    a.axvline(-2, color=DARK, lw=0.8, ls="--"); a.axvline(2, color=DARK, lw=0.8, ls="--")
    p = R["R1"]["definition"]["thr"][1]["ctrl"]
    a.text(3.5, h.max() * 0.45, f"|z| > 2\n平常占 {p:.1%}", ha="center", fontsize=7.5, color=ORANGE)
    a.text(0, h.max() * 1.06, "|z| ≤ 2:不算影響市場", ha="center", fontsize=7.5, color=DARK)
    a.set_xlabel("發文後 1 分鐘報酬的 z 分數"); a.set_ylabel("占對照時點的比例")
    a.set_title("(a) 平常沒有貼文時,z 的分布"); a.set_xlim(-5.2, 5.2); a.set_ylim(0, h.max() * 1.18)
    a.set_yticks([0, 0.05, 0.10], ["0%", "5%", "10%"])
    groups = [("ctrl", "平常\n(沒有貼文)", GREY), ("other", "其他貼文", BLUE), ("kw", "提到貿易\n政策的貼文", ORANGE)]
    for j, (k, lab) in enumerate((("R1", "1 分鐘"), ("R5", "5 分鐘"))):
        t = next(r for r in R[k]["definition"]["thr"] if r["thr"] == 2.0)
        for i, (g, gl, c) in enumerate(groups):
            x = j * 3.6 + i
            if g == "ctrl":
                v, lo, hi = t["ctrl"], None, None
            else:
                v, lo, hi = t[g]["rate"], t[g]["lo"], t[g]["hi"]
            b.bar(x, v, width=0.8, color=c, lw=0)
            b.text(x, v + 0.008, f"{v:.0%}", ha="center", fontsize=7.5, color=DARK)
        b.text(j * 3.6 + 1, -0.065, f"發文後 {lab}", ha="center", fontsize=8, color=DARK)
    b.set_xticks([]); b.set_ylim(0, 0.27); b.set_yticks([0, 0.1, 0.2, 0.3], ["0%", "10%", "20%", "30%"])
    b.set_ylabel("|z| > 2 的比例"); b.set_title("(b) 被標為「影響市場」的比例")
    b.legend(handles=[Patch(color=c, label=gl.replace("\n", "")) for _, gl, c in groups], loc="upper right", fontsize=6.8, handlelength=1.0, borderaxespad=0.2)
    fig.tight_layout(w_pad=2)
    fig.savefig(FIG / "fig1_groundtruth.pdf", bbox_inches="tight"); fig.savefig(FIG / "fig1_groundtruth.png", bbox_inches="tight"); plt.close(fig)


def fig_split():
    fig, a = plt.subplots(figsize=(W, 2.2))
    rows = [(v, "驗證") for v in range(3, 8)] + [(8, "測試")]
    for i, (mth, kind) in enumerate(rows):
        y = len(rows) - 1 - i
        for j in range(1, mth):
            a.add_patch(plt.Rectangle((j - 0.45, y - 0.36), 0.9, 0.72, color=BLUE, lw=0))
        a.add_patch(plt.Rectangle((mth - 0.45, y - 0.36), 0.9, 0.72, color=LIGHT if kind == "驗證" else ORANGE, lw=0))
        a.text(0.35, y, f"{kind} {mth} 月", ha="right", va="center", fontsize=7, color=DARK)
    a.set_xlim(-0.9, 12.6); a.set_ylim(-0.6, len(rows) - 0.3)
    a.set_xticks(range(1, 13), [f"{k}月" for k in range(1, 13)]); a.set_yticks([])
    a.spines["left"].set_visible(False); a.tick_params(axis="x", length=0)
    a.legend(handles=[Patch(color=BLUE, label="訓練"), Patch(color=LIGHT, label="驗證 (選超參數、定門檻)"),
                      Patch(color=ORANGE, label="測試 (只預測一次)")], loc="center right", fontsize=7.5, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_split.pdf"); fig.savefig(FIG / "fig2_split.png"); plt.close(fig)


MAIN = [("關鍵字規則", "關鍵字規則", GREY), ("Multinomial NB", "Multinomial NB", BLUE),
        ("kNN", "kNN", BLUE), ("線性 SVM", "線性 SVM", BLUE), ("邏輯斯迴歸", "邏輯斯迴歸", BLUE)]


def fig_res():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
    for ax, k, ttl in zip(axes, ("R1", "R5"), ("發文後 1 分鐘", "發文後 5 分鐘")):
        M = R[k]["models"]
        for i, (key, lab, c) in enumerate(MAIN[::-1]):
            v = M[key]["auc"]
            ax.barh(i, v - 0.5, left=0.5, height=0.62, color=c, lw=0)
            ax.text(v + 0.004, i, f"{v:.2f}", va="center", fontsize=7.5, color=DARK)
        ax.axvline(0.5, color=GREY, lw=0.8, ls="--")
        ax.set_xlim(0.45, 0.68); ax.set_ylim(-0.6, len(MAIN) - 0.4)
        ax.set_title(ttl); ax.set_xlabel("樣本外 ROC-AUC (0.5 = 隨機)")
    axes[0].set_yticks(range(len(MAIN)), [m[1] for m in MAIN[::-1]])
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG / "fig3_results.pdf", bbox_inches="tight"); fig.savefig(FIG / "fig3_results.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    style(); fig_gt(); fig_split(); fig_res(); print("ok")
