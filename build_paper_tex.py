"""產生 LaTeX 論文:paper/paper.tex (數字讀 out/v4_results.json),再用 xelatex 編譯。用法: python build_paper_tex.py <輸出資料夾>"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
R = json.loads((OUT / "v4_results.json").read_text(encoding="utf-8"))
DST = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "paper"
(DST / "figures").mkdir(parents=True, exist_ok=True)
for f in ("fig1_groundtruth.pdf", "fig2_split.pdf", "fig3_results.pdf"):
    shutil.copy(OUT / "paper_figures" / f, DST / "figures" / f)

A, B = R["R1"], R["R5"]
MA, MB, DA, DB = A["models"], B["models"], A["definition"], B["definition"]
LR, SVM, KW, MK, LM = "邏輯斯迴歸", "線性 SVM", "關鍵字規則", "市場狀態", "邏輯斯迴歸 + 市場狀態"
t2 = lambda D: next(r for r in D["thr"] if r["thr"] == 2.0)  # noqa: E731
a2, b2 = t2(DA), t2(DB)


def pc(x, d=1):
    return f"{x * 100:.{d}f}\\%"


def rci(v):
    return pc(v['rate'])


def ci(v, k="auc"):
    return f"{v[k]:.3f}"


def pv(p):
    return "< 0.001" if p <= 0.001 else f"= {p:.3f}"


thr_rows = ""
for nm, D in (("1 分鐘", DA), ("5 分鐘", DB)):
    for r in D["thr"]:
        thr_rows += (f"{nm} & {r['thr']:g} & {pc(r['normal'])} & {pc(r['ctrl'])} & {rci(r['all'])} & {rci(r['kw'])} & "
                     f"{rci(r['other'])} & {rci(r['pre'])} \\\\\n")
        nm = ""
    thr_rows += "\\addlinespace\n"

MAIN = [(KW, "關鍵字規則", "基準"), ("Multinomial NB", "Multinomial NB", "文字"), ("kNN", "kNN", ""),
        (SVM, "線性 SVM", ""), (LR, "邏輯斯迴歸", "")]


def main_rows(M, prev):
    s = f"基準 & 隨機 (理論值) & 0.500 & {prev:.3f} & {pc(prev)} & -- & -- & 0.00 \\\\\n"
    for k, nm, g in MAIN:
        v = M[k]
        if g in ("文字", "文字 + 市場"):
            s += "\\addlinespace\n"
        s += (f"{'' if g == '基準' else g} & {nm} & {ci(v)} & {ci(v, 'ap')} & {pc(v['precision'])} & {pc(v['recall'])} & {v['f1']:.3f} & "
              f"{v['mcc']:.2f} \\\\\n")
    return s


ABL = [("權重:(1+log tf)×idf", "$(1+\\log \\mathrm{tf})\\times \\mathrm{idf}$,unigram + bigram (主要設定)"), ("權重:二元", "權重改為二元 (出現/沒出現)"),
       ("權重:tf", "權重改為原始詞頻 tf"), ("權重:1+log tf", "權重改為 $1+\\log \\mathrm{tf}$ (不乘 idf)"), ("只用 unigram", "只用 unigram"),
       ("加 Porter stemming", "加上 Porter stemming"), ("χ² 選 1000 詞", "$\\chi^2$ 特徵選擇,保留 1,000 個詞"),
       ("χ² 選 200 詞", "$\\chi^2$ 特徵選擇,保留 200 個詞")]
abl_rows = "".join(f"{nm} & {MA[k]['auc']:.3f} & {MA[k]['ap']:.3f} & {MB[k]['auc']:.3f} & {MB[k]['ap']:.3f} \\\\\n" for k, nm in ABL)
month_rows = "".join(f"{x['month']} 月 & {x['n_train']} & {x['pos_train']} & {B['by_month'][i]['pos_train']} & 3--{x['month'] - 1} 月 & "
                     f"{x['n']} & {x['pos']} & {B['by_month'][i]['pos']} \\\\\n" for i, x in enumerate(A["by_month"]))


def sens_rows():
    s = ""
    for nm, key in (("主要定義:$\\sigma_h$ 為同時段波動,$|z|>2$", None), ("門檻改為 $|z|>2.5$", "thr2.5"),
                    ("$\\sigma_h$ 改為合併波動,$|z|>2$", "pooled")):
        for h, X in (("1 分鐘", A), ("5 分鐘", B)):
            M = X["models"] if key is None else X["sens"][key]["models"]
            s += f"{nm} & {h} & {M[LR]['pos']} & {ci(M[KW])} & {ci(M[MK])} & {ci(M[LR])} & {ci(M[LM])} \\\\\n"
            nm = ""
        s += "\\addlinespace\n"
    return s


piA = (a2["all"]["rate"] - a2["ctrl"]) / a2["all"]["rate"]
terms = "、".join(f"{t['term']} ({t['pos']}/{t['pos'] + t['neg']})" for t in A["terms"][:8])
V = dict(
    NPOSTS=f"{R['n_posts']:,}", NISO=R["n_iso"], N=DA["n"], NKW=DA["n_kw"], NOTHER=DA["n"] - DA["n_kw"], NCTRL=f"{DA['n_ctrl']:,}",
    MEDR=f"{DA['med_abs_r']:.1f}", MEDS=f"{DA['med_sigma']:.1f}", MEDS5=f"{DB['med_sigma']:.1f}",
    A_ALL=pc(a2["all"]["rate"]), A_KW=pc(a2["kw"]["rate"]), A_OTHER=pc(a2["other"]["rate"]), A_CTRL=pc(a2["ctrl"]), A_PRE=pc(a2["pre"]["rate"]),
    A_NORM=pc(a2["normal"]), A_KWX=f"{a2['kw']['rate'] / a2['ctrl']:.1f}", A_POS=a2["all"]["k"], A_KWPOS=a2["kw"]["k"],
    B_ALL=pc(b2["all"]["rate"]), B_KW=pc(b2["kw"]["rate"]), B_OTHER=pc(b2["other"]["rate"]), B_CTRL=pc(b2["ctrl"]), B_PRE=pc(b2["pre"]["rate"]),
    B_KWCI=f"{b2['kw']['lo'] * 100:.0f}--{b2['kw']['hi'] * 100:.0f}\\%",
    A_EXP=f"{a2['ctrl'] * DA['n']:.0f}", PI=f"{piA * 100:.0f}\\%", NOISE=f"{(1 - piA) * 100:.0f}\\%",
    RATIO_LO=pc(DA["null_by_ratio"][0]), RATIO_HI=pc(DA["null_by_ratio"][-1], 0),
    THRROWS=thr_rows, MAINA=main_rows(MA, A["prevalence"]), MAINB=main_rows(MB, B["prevalence"]), ABLROWS=abl_rows,
    MONTHROWS=month_rows, SENSROWS=sens_rows(), TERMS=terms,
    NTEST=MA[LR]["n"], POSA=MA[LR]["pos"], POSB=MB[LR]["pos"], PREVA=pc(A["prevalence"]), PREVB=pc(B["prevalence"]),
    LRA=f"{MA[LR]['auc']:.2f}", LRB=f"{MB[LR]['auc']:.2f}", LRA3=f"{MA[LR]['auc']:.3f}", LRB3=f"{MB[LR]['auc']:.3f}",
    MKA=f"{MA[MK]['auc']:.2f}", MKB=f"{MB[MK]['auc']:.2f}", LMA=f"{MA[LM]['auc']:.2f}", LMB=f"{MB[LM]['auc']:.2f}",
    KWA=f"{MA[KW]['auc']:.2f}", KWB=f"{MB[KW]['auc']:.2f}", KNNB=f"{MB['kNN']['auc']:.2f}",
    LRA_P=pc(MA[LR]["precision"], 0), LRA_R=pc(MA[LR]["recall"], 0), LRB_P=pc(MB[LR]["precision"], 0), LRB_R=pc(MB[LR]["recall"], 0),
    MKA_P=pc(MA[MK]["precision"], 0), MKA_R=pc(MA[MK]["recall"], 0),
    P_RAND_A=pv(A["sig"][LR]["隨機"]["auc"]), P_RAND_B=pv(B["sig"][LR]["隨機"]["auc"]),
    P_KW_A=pv(A["sig"][LR][KW]["auc"]), P_KW_B=pv(B["sig"][LR][KW]["auc"]),
    P_MK_A=pv(A["sig"][LR][MK + "_rev"]["auc"]), P_MK_B=pv(B["sig"][LR][MK + "_rev"]["auc"]),
    P_LM_A=pv(A["sig"][LM][MK]["auc"]), P_LM_B=pv(B["sig"][LM][MK]["auc"]),
    POOL_CTRL=pc(A["sens"]["pooled"]["ctrl"]), POOL_MKA=f"{A['sens']['pooled']['models'][MK]['auc']:.2f}",
    POOL_MKB=f"{B['sens']['pooled']['models'][MK]['auc']:.2f}", POOL_LRA=f"{A['sens']['pooled']['models'][LR]['auc']:.2f}",
    POOL_LRB=f"{B['sens']['pooled']['models'][LR]['auc']:.2f}",
)
# 各主題貼文超過門檻的比例 (事後檢查)
import pandas as pd  # noqa: E402
_c = pd.read_parquet(OUT / "corpus_v4.parquet")
_c = _c[_c["labeled"]].dropna(subset=["R1", "sigseas_R1"])
_hit = ((_c["R1"] / _c["sigseas_R1"]).abs() > 2).values
_t = _c["text_clean"].str.lower()
_TRADE = r"\b(?:tariffs?|trade|reciprocal|imports?|exports?|duties|china|chinese|xi|canada|mexico|eu|european union|japan|deal)\b"
_tr = _t.str.contains(_TRADE, regex=True).values
TOPICS = [("貿易對手國", "Canada, Mexico, EU, Japan", r"\b(?:canada|mexico|eu|european union|japan)\b", False),
          ("中國", "China, Chinese, Xi", r"\b(?:china|chinese|xi)\b", False),
          ("關稅、貿易", "tariff, trade, reciprocal, import, duties, deal", r"\b(?:tariffs?|trade|reciprocal|imports?|exports?|duties|deal)\b", False),
          ("戰爭、外交", "Russia, Ukraine, Putin, Iran, Israel, Gaza, war", r"\b(?:russia|ukraine|putin|iran|israel|gaza|hamas|war|ceasefire)\b", True),
          ("聯準會、利率", "Fed, Powell, interest rate, inflation", r"\b(?:fed|federal reserve|powell|interest rates?|inflation)\b", True),
          ("能源", "oil, gas, energy, OPEC", r"\b(?:oil|gas|energy|opec)\b", True),
          ("選舉、國內政治", "Democrat, Biden, election, fake news, radical left", r"\b(?:democrats?|biden|election|fake news|radical left|republicans?)\b", True),
          ("移民、邊境", "border, immigration, illegal, migrant", r"\b(?:border|immigration|illegal|migrants?|deport\w*)\b", True),
          ("股市、經濟", "stock, market, economy, jobs", r"\b(?:stocks?|stock market|markets?|economy|jobs|dow|nasdaq)\b", True)]
rows = []
for nm, kws, pat, excl in TOPICS:
    m = _t.str.contains(pat, regex=True).values
    if excl:
        m = m & ~_tr
    rows.append((nm, kws, int(m.sum()), _hit[m].mean()))
topic_rows = ""
for i, (nm, kws, n, r) in enumerate(rows):
    if i == 3:
        topic_rows += "\\addlinespace\n"
    topic_rows += f"{nm} & {kws} & {n} & {pc(r)} \\\\\n"
V["TOPICROWS"] = topic_rows
tex = (ROOT / "paper_template.tex").read_text(encoding="utf-8")
for k, v in V.items():
    tex = tex.replace(f"@@{k}@@", str(v))
assert "@@" not in tex, [x[:20] for x in tex.split("@@")[1::2]]
(DST / "paper.tex").write_text(tex, encoding="utf-8")
for _ in range(2):
    r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], cwd=DST, capture_output=True, text=True)
print(r.stdout[-1500:] if r.returncode else "compiled")
