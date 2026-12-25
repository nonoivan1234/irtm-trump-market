"""
報告用圖 (matplotlib,不依賴其他繪圖套件)

輸入: out/llm_label_events.parquet、out/final_results.json (final_experiments.py 產生)
輸出: out/figures/fig1_horizon.png … fig4_ranking.png (A4 報告全文寬 6.3 吋,400 dpi)

用法: python make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FIG = OUT / "figures"
W = 6.3                                    # A4 報告全文寬 (吋)
BLUE, ORANGE, GREY, DARK = "#0072B2", "#D55E00", "#9a9a9a", "#333333"
rng = np.random.default_rng(0)


def style() -> None:
    plt.rcParams.update({
        "font.family": ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42,
    })


def day_boot(x: pd.Series, days: pd.Series, n: int = 2000):
    df = pd.DataFrame({"x": np.asarray(x, float), "d": np.asarray(days)}).dropna()
    g = df.groupby("d")["x"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    bs = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(s), len(s)) for _ in range(n))]
    return df["x"].mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(df)


def fig1_horizon(ev: pd.DataFrame):
    """政策貼文 vs 其他:發文後波動超過平常同時段中位數的比例,隨時間長度。"""
    pol = ev["text_clean"].str.lower().str.contains(
        r"\b(?:tariffs?|trade|reciprocal|imports?|exports?|duties|china|chinese|xi|canada|mexico|eu|european union|japan|deal)\b",
        regex=True)
    hs = [1, 2, 3, 5, 10, 15, 30, 60]
    fig, ax = plt.subplots(figsize=(W, 2.7))
    xs = np.arange(len(hs))
    for mask, name, col, off, mk in ((pol, f"政策貼文 ({int(pol.sum())} 篇)", BLUE, -0.08, "o"),
                                     (~pol, f"其他貼文 ({int((~pol).sum())} 篇)", GREY, 0.08, "s")):
        st = [day_boot((ev.loc[mask, f"abn{h}"] > 1).astype(float).where(ev.loc[mask, f"abn{h}"].notna()),
                       ev.loc[mask, "day"]) for h in hs]
        m = np.array([s[0] for s in st]) * 100
        lo = np.array([s[1] for s in st]) * 100
        hi = np.array([s[2] for s in st]) * 100
        ax.errorbar(xs + off, m, yerr=[m - lo, hi - m], fmt=mk + "-", color=col, ms=4.5, lw=1.4,
                    elinewidth=1, capsize=0, label=name, zorder=3 if col == BLUE else 2)
    ax.axhline(50, color=DARK, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.annotate("沒有效果\n= 50%", xy=(1.01, 50), xycoords=("axes fraction", "data"), fontsize=8, color=DARK,
                ha="left", va="center", annotation_clip=False)
    ax.set_xticks(xs, [f"{h}" for h in hs])
    ax.set_xlabel("發文後經過時間 (分鐘)")
    ax.set_ylabel("波動超過平常的比例 (%)")
    ax.set_ylim(38, 76)
    ax.set_title("政策貼文只在發文後 1 分鐘明顯比平常波動大")
    ax.legend(loc="upper right", ncol=2, handlelength=1.6)
    ax.margins(x=0.04)
    return fig


def fig2_categories(ev: pd.DataFrame):
    """語言模型分類:各類貼文發文後 5 分鐘落在異常波動前 10% 的比例。"""
    names = {"policy_threat": "威脅、預告", "policy_action": "宣布實際行動", "negotiation": "談判進度",
             "market_econ": "經濟、股市評論", "personal_other": "個人、其他",
             "politics_other": "國內政治", "repost_quote": "轉貼引言、新聞"}
    a = ev["abn5"]
    top = (a > a.quantile(0.9)).astype(float).where(a.notna())
    rows = []
    for k, lab in names.items():
        m = ev["cat"] == k
        mu, lo, hi, n = day_boot(top[m], ev.loc[m, "day"])
        rows.append((lab, n, mu * 100, lo * 100, hi * 100, k))
    rows.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ys = np.arange(len(rows))
    for y, (lab, n, mu, lo, hi, k) in zip(ys, rows):
        col = BLUE if k in ("policy_threat", "policy_action") else GREY
        ax.plot([lo, hi], [y, y], color=col, lw=1.4, solid_capstyle="butt")
        ax.plot(mu, y, "o", color=col, ms=5.5, zorder=3)
    ax.set_yticks(ys, [f"{r[0]} ({r[1]})" for r in rows])
    ax.axvline(10, color=DARK, lw=0.8, ls=(0, (4, 3)))
    ax.text(10.8, -0.75, "隨機 = 10%", fontsize=8, color=DARK, va="bottom")
    ax.set_xlabel("發文後 5 分鐘落在異常波動前 10% 的比例 (%)，括號為篇數")
    ax.set_xlim(-2, 58)
    ax.set_ylim(-0.9, len(rows) - 0.4)
    ax.set_title("威脅類貼文最常引發大波動，轉貼與國內政治不高於隨機")
    return fig


def fig3_direction(res: dict):
    """升級 / 降溫:發文後 z 的平均與 95% CI。"""
    ev = pd.read_parquet(OUT / "llm_label_events.parquet")
    hs = [1, 2, 5, 15, 30]
    fig, ax = plt.subplots(figsize=(W, 2.8))
    xs = np.arange(len(hs))
    for t, name, col, off, mk in (("deescalate", "降溫類 (暫緩、協議、談判順利)", BLUE, 0.07, "^"),
                                  ("escalate", "升級類 (加徵關稅、制裁、威脅)", ORANGE, -0.07, "v")):
        m = ev["trade"] == t
        st = [day_boot(ev.loc[m, f"z{h}"].clip(-10, 10), ev.loc[m, "day"]) for h in hs]
        mu = np.array([s[0] for s in st])
        lo = np.array([s[1] for s in st])
        hi = np.array([s[2] for s in st])
        ax.errorbar(xs + off, mu, yerr=[mu - lo, hi - mu], fmt=mk + "-", color=col, ms=5.5, lw=1.4,
                    elinewidth=1, capsize=0, label=f"{name}，{int(m.sum())} 篇")
    ax.axhline(0, color=DARK, lw=0.8)
    ax.annotate("0 =\n沒有反應", xy=(1.01, 0), xycoords=("axes fraction", "data"), fontsize=8, color=DARK,
                ha="left", va="center", annotation_clip=False)
    ax.set_xticks(xs, [f"{h}" for h in hs])
    ax.set_xlabel("發文後經過時間 (分鐘)")
    ax.set_ylabel("台指期報酬 z (正 = 漲)")
    ax.set_ylim(-2.2, 1.9)
    ax.set_title("升級類貼文後台指期下跌並持續 30 分鐘，降溫類的漲勢 5 分鐘內消失")
    ax.legend(loc="upper right", handlelength=1.6)
    ax.margins(x=0.04)
    return fig


def fig4_ranking(res: dict):
    """排序任務 AUC (樣本外) 與 95% CI。"""
    meths = [("vader_abs", "VADER 情緒"), ("labels", "語言模型標籤"), ("tfidf", "TF-IDF"),
             ("tfidf+labels", "TF-IDF + 標籤")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, h in zip(axes, (1, 5)):
        ys = np.arange(len(meths))
        for y, (k, lab) in zip(ys, meths):
            r = res[f"rank_{k}_{h}m"]
            col = BLUE if k == "tfidf+labels" else GREY
            ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=1.4)
            ax.plot(r["auc"], y, "o", color=col, ms=5.5, zorder=3)
            ax.text(r["hi"] + 0.012, y, f"{r['auc']:.2f}", va="center", fontsize=8, color=DARK)
        ax.axvline(0.5, color=DARK, lw=0.8, ls=(0, (4, 3)))
        ax.set_xlim(0.38, 0.86)
        ax.set_xlabel("AUC (0.5 = 隨機)")
        ax.set_title(f"發文後 {h} 分鐘")
    axes[0].set_yticks(np.arange(len(meths)), [m[1] for m in meths])
    axes[1].tick_params(axis="y", length=0)
    axes[1].spines["left"].set_visible(False)
    fig.suptitle("只看文字就能把會動市場的貼文排到前面；純情緒分數做不到", x=0.02, ha="left", fontsize=9, y=1.04)
    return fig


def main() -> dict:
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(OUT / "llm_label_events.parquet")
    res = json.loads((OUT / "final_results.json").read_text(encoding="utf-8"))
    figs = {"fig1_horizon": fig1_horizon(ev), "fig2_categories": fig2_categories(ev),
            "fig3_direction": fig3_direction(res), "fig4_ranking": fig4_ranking(res)}
    for name, f in figs.items():
        f.savefig(FIG / f"{name}.png")
    return figs


if __name__ == "__main__":
    main()
