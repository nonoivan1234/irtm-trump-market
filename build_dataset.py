"""
IRTM Final Project — 川普 Truth Social 貼文 × 台指期 (TXFR1) 短期報酬標籤

把每篇貼文對齊到永豐 API 抓的台指期 1 分 K (data/tx.parquet),
產生「發文後 30 分鐘」報酬與 上漲 / 下跌 / 持平 標籤。

用法 (在專案根目錄):
    python build_dataset.py --posts path/to/full_archive_posts.parquet
    # 或不給 --posts,會嘗試用 huggingface_hub 下載 (需要 pip install huggingface_hub)

輸出:
    out/posts_tx_labeled.parquet   一列一篇貼文 (含文字、標籤、報酬、z 分數)
    out/posts_tx_labeled.csv       同上,方便組員用 Excel 看
    out/summary.txt                配對率、標籤分布等

────────────────────────────────────────────────────────────────────
標籤定義
────────────────────────────────────────────────────────────────────
TX K 棒以「bar 開始時刻」標記 (台北時間, naive),bar 的 close = start+1 分鐘時的價格。
貼文時間只精確到分鐘 (P = 該分鐘的起點,真實發文時刻 ∈ [P, P+1))。

* 交易段 (segment):按時鐘定義 — 日盤 08:45–13:45、夜盤 15:00–隔日 05:00。
  不用成交間隔切,因為 2025/4/7、4/10 這種跌停鎖死的日子成交很稀疏。
  週末「日盤」的零星成交 (2025-11-22、12-06) 當雜訊剔除。

* base price:最後一根「結束時刻 ≤ P」的 bar 的 close → 保證是發文前就存在的價格。

* in_session   (P 落在某交易段內,且 P+31 分仍在同一段):
      horizon = P+31 分時點的 as-of 價 (該時點前最後一筆成交;≥ 30 分鐘,扣掉分鐘精度誤差)
* off_session  (P 落在盤外):
      horizon = 下一段開盤後 30 分鐘的 close;base = 上一段最後一根 close
* cross_session(盤中發文但 30 分鐘內收盤):
      跟 off_session 一樣,用下一段開盤後 30 分鐘

報酬 r = log(horizon / base)。為了讓不同波動環境可比,再算
    z = r / sigma
    sigma (in_session)    = 過去 20 個交易日、「同一個 30 分鐘時段」的 1 分 K 波動 × sqrt(30)
                            (分時段估,避免持平標籤只反映「安靜時段」)
    sigma (off/cross)     = 過去 40 次「同類型跳空」(夜→日、日→夜) 報酬的標準差
只用發文日「之前」的資料估 sigma,避免前視。
label: z > k → up, z < -k → down, 其餘 flat (k 預設 0.5,可用 --k 調)。

另外標 cluster_id:多篇貼文對到同一個 horizon bar 或彼此間隔 < 30 分鐘就歸同一群,
切 train/val/test 時要整群 (其實整個交易日) 放一起,避免同一段價格變動同時出現在兩邊。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TX_PATH = ROOT / "data" / "tx.parquet"   # 台指期 TXFR1 1 分 K (永豐 API,來源:Sino-TradingBot 的 data/processed/tx.parquet)
OUT_DIR = ROOT / "out"

HF_REPO = "Cameronk199/donald-trump-truth-social-posts"
HF_SUBSET = "full_archive_posts"


HORIZON = pd.Timedelta(minutes=30)
ONE_MIN = pd.Timedelta(minutes=1)
TZ_LOCAL = "Asia/Taipei"


# ───────────────────────── posts ─────────────────────────
def load_posts(path: str | None) -> pd.DataFrame:
    if path:
        p = Path(path)
        df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)
    else:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:  # pragma: no cover
            raise SystemExit("沒給 --posts,也沒裝 huggingface_hub。"
                             "pip install huggingface_hub 或手動下載 parquet 後用 --posts 指定。") from e
        local = snapshot_download(HF_REPO, repo_type="dataset",
                                  revision="refs/convert/parquet",
                                  allow_patterns=[f"{HF_SUBSET}/*"])
        files = sorted(Path(local, HF_SUBSET).rglob("*.parquet"))
        if not files:
            raise SystemExit(f"在 {local} 找不到 {HF_SUBSET} 的 parquet")
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    keep = [c for c in ("truth_id", "created_at_utc", "content_text", "post_type",
                        "is_quote", "is_retruth", "truth_url") if c in df.columns]
    df = df[keep].copy()
    # 資料集時間欄位不帶時區,欄位名寫 _utc → 視為 UTC
    t = pd.to_datetime(df["created_at_utc"], utc=True)
    df["created_at_utc"] = t
    df["created_at_tpe"] = t.dt.tz_convert(TZ_LOCAL).dt.tz_localize(None)
    df["created_at_et"] = t.dt.tz_convert("America/New_York").dt.tz_localize(None)
    df["content_text"] = df["content_text"].fillna("")
    if "truth_id" in df.columns:
        df = df.drop_duplicates("truth_id")
    return df.sort_values("created_at_tpe").reset_index(drop=True)


# ───────────────────────── TX bars ─────────────────────────
def load_tx(path: Path = TX_PATH) -> pd.DataFrame:
    tx = pd.read_parquet(path)[["open", "high", "low", "close", "volume", "session"]]
    tx = tx[~tx.index.duplicated(keep="last")].sort_index()
    # 交易段按「時鐘」定義,不用成交間隔 (跌停鎖死的日子成交很稀疏,用間隔會切碎)
    #   日盤: 當天 08:45–13:45 ;夜盤: 15:00 起到隔天 05:00,歸屬 15:00 那天
    idx = tx.index
    sess_date = idx.normalize()
    early = (idx.hour < 8) & (tx["session"].values == "night")
    sess_date = sess_date.where(~early, sess_date - pd.Timedelta(days=1))
    tx["sess_date"] = sess_date
    # 週末的「日盤」只有零星成交 (2025-11-22、12-06 這種),視為雜訊剔除
    junk = (tx["session"] == "day") & (tx["sess_date"].dt.dayofweek >= 5)
    tx = tx[~junk].copy()
    key = tx["sess_date"].astype(str) + "_" + tx["session"]
    tx["seg"] = (key != key.shift()).cumsum().values - 1
    tx["end"] = tx.index + ONE_MIN           # bar 結束時刻 = close 的時間點
    return tx


def segment_table(tx: pd.DataFrame) -> pd.DataFrame:
    g = tx.reset_index().groupby("seg")
    seg = pd.DataFrame({
        "first_start": g["datetime"].first(),
        "last_end": g["end"].last(),
        "first_session": g["session"].first(),
        "n_bars": g.size(),
    })
    return seg


def insession_sigma(tx: pd.DataFrame, lookback_days: int = 20) -> pd.DataFrame:
    """
    盤中 30 分鐘報酬的波動估計,**依 30 分鐘時段分開估** (日期 × 時段 表)。
    台指盤中波動有很強的日內季節性 (08:45 開盤、21:30 美股開盤大,凌晨 2–5 點很小),
    如果用全天平均,「持平」標籤會變成「安靜時段」的代名詞。
    每格 = 過去 N 個有資料的日子裡,該時段 1 分 K log 報酬的變異數率 × 30,shift(1) 不含當天。
    """
    lr = np.log(tx["close"]).diff()
    lr[tx["seg"].diff() != 0] = np.nan       # 跨段的跳空不算進盤中波動
    day = tx.index.normalize()
    bucket = tx.index.floor("30min").strftime("%H:%M")
    g = pd.DataFrame({"day": day, "b": bucket, "sq": lr ** 2, "n": lr.notna().astype(int)})
    g = g.groupby(["day", "b"])[["sq", "n"]].sum()
    sq = g["sq"].unstack("b")
    n = g["n"].unstack("b")
    roll_sq = sq.rolling(lookback_days, min_periods=5).sum().shift(1)
    roll_n = n.rolling(lookback_days, min_periods=5).sum().shift(1)
    var_1m = roll_sq / roll_n.replace(0, np.nan)
    return np.sqrt(var_1m * HORIZON.total_seconds() / 60)


def gap_returns(tx: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    """每次「上一段收盤 → 下一段開盤後 30 分」的報酬,用來估盤外標籤的 sigma。"""
    ends = tx["end"].values
    close = tx["close"].values
    rows = []
    seg_ids = seg.index.values
    last_close = tx.groupby("seg")["close"].last()
    for prev, nxt in zip(seg_ids[:-1], seg_ids[1:]):
        target = seg.at[nxt, "first_start"] + HORIZON
        i = np.searchsorted(ends, np.datetime64(target), side="right") - 1
        if i < 0 or tx["seg"].iat[i] != nxt:
            continue
        rows.append({"seg": nxt, "kind": seg.at[nxt, "first_session"],
                     "t": seg.at[nxt, "first_start"],
                     "r": np.log(close[i] / last_close[prev])})
    g = pd.DataFrame(rows).set_index("seg")
    # 同類型 (開日盤 / 開夜盤) 的過去 40 次跳空標準差,shift(1) 不含自己
    g["sigma"] = g.groupby("kind")["r"].transform(
        lambda s: s.rolling(40, min_periods=10).std().shift(1))
    return g


# ───────────────────────── 對齊 + 標籤 ─────────────────────────
def label_posts(posts: pd.DataFrame, tx: pd.DataFrame, k: float) -> pd.DataFrame:
    seg = segment_table(tx)
    sig_in = insession_sigma(tx)
    gaps = gap_returns(tx, seg)

    ends = tx["end"].values
    starts = tx.index.values
    close = tx["close"].values
    segs = tx["seg"].values
    seg_first = seg["first_start"].values
    seg_last = seg["last_end"].values

    P = posts["created_at_tpe"].dt.floor("min").values
    out = {c: [] for c in ("label_type", "base_time", "base_px", "hz_time", "hz_px",
                           "seg_id", "sigma")}

    for p in P:
        nan = (None, pd.NaT, np.nan, pd.NaT, np.nan, -1, np.nan)
        b = np.searchsorted(ends, p, side="right") - 1        # 最後一根 end ≤ P
        if b < 0:
            [out[c].append(v) for c, v in zip(out, ("no_price",) + nan[1:])]
            continue
        sb = segs[b]
        # P 是否落在 segment sb 之內 (盤中)?
        in_seg = seg_first[sb] <= p < seg_last[sb]
        # horizon 價格一律 as-of:目標時點前最後一筆成交 (跌停鎖死時就是鎖住的價)
        target = p + np.timedelta64(31, "m")      # 真實發文 ∈ [P, P+1) → 至少 30 分鐘
        if in_seg and target <= seg_last[sb]:
            kind, hseg = "in_session", sb
        else:
            nxt = sb + 1
            if nxt >= len(seg_first):
                [out[c].append(v) for c, v in zip(out, ("no_next_session",) + nan[1:])]
                continue
            target = seg_first[nxt] + np.timedelta64(30, "m")
            kind = "cross_session" if in_seg else "off_session"   # cross: 盤中發文但 30 分內收盤
            hseg = nxt
        h = np.searchsorted(ends, target, side="right") - 1
        if h < 0 or segs[h] != hseg:                # 新一段開盤 30 分內還沒成交 → 用該段第一筆
            h = np.searchsorted(segs, hseg, side="left")
        if h >= len(ends) or segs[h] != hseg:
            [out[c].append(v) for c, v in zip(out, ("no_horizon_bar",) + nan[1:])]
            continue
        if kind == "in_session":
            pt = pd.Timestamp(p)
            b_ = pt.floor("30min").strftime("%H:%M")
            try:
                s = sig_in.at[pt.normalize(), b_]
            except KeyError:
                s = np.nan
        else:                                       # off / cross 都用同類跳空的 sigma 近似
            s = gaps["sigma"].get(hseg, np.nan)
        out["label_type"].append(kind)
        out["base_time"].append(pd.Timestamp(ends[b]))
        out["base_px"].append(close[b])
        out["hz_time"].append(pd.Timestamp(ends[h]))
        out["hz_px"].append(close[h])
        out["seg_id"].append(int(hseg))
        out["sigma"].append(s)

    res = posts.copy()
    for c, v in out.items():
        res[c] = v
    res["ret_log"] = np.log(res["hz_px"] / res["base_px"])
    res["ret_bp"] = res["ret_log"] * 1e4
    res["z"] = res["ret_log"] / res["sigma"]
    res["label"] = np.select([res["z"] > k, res["z"] < -k], ["up", "down"], "flat")
    res.loc[res["z"].isna(), "label"] = None

    # 交易日 (以 horizon bar 所在的台指交易日):夜盤歸到下一個日盤日,方便按交易日切資料
    hz = pd.to_datetime(res["hz_time"])
    td = hz.dt.normalize()
    td = td.where(hz.dt.hour < 15, td + pd.Timedelta(days=1))
    res["trade_date"] = td

    # 發文到 horizon 的等待時間:盤外貼文可能等一整個週末甚至春節 (>200h),
    # 這種長期累積報酬跟單篇貼文關係很弱,建模時建議用 --max-wait-h 或自己篩
    res["wait_h"] = (pd.to_datetime(res["hz_time"]) - res["created_at_tpe"]).dt.total_seconds() / 3600

    # 可用文字:去掉網址、"RT:" 前綴後至少 3 個英文字。空白 / 純連結 / 純轉推的貼文標 False
    clean = (res["content_text"].str.replace(r"https?://\S+", " ", regex=True)
             .str.replace(r"^\s*RT[:\s]", " ", regex=True))
    res["text_clean"] = clean.str.replace(r"\s+", " ", regex=True).str.strip()
    res["has_text"] = res["text_clean"].str.count(r"[A-Za-z]{2,}") >= 3

    # cluster:同一個 horizon bar 或與前一篇間隔 < 30 分鐘
    t = res["created_at_tpe"]
    new = (t.diff() >= HORIZON) & (res["hz_time"] != res["hz_time"].shift())
    res["cluster_id"] = new.cumsum()
    res["cluster_size"] = res.groupby("cluster_id")["cluster_id"].transform("size")
    return res


def summarize(res: pd.DataFrame, k: float) -> str:
    lines = [f"posts total: {len(res):,}",
             f"period (TPE): {res['created_at_tpe'].min()} ~ {res['created_at_tpe'].max()}",
             "", "label_type counts:", res["label_type"].value_counts(dropna=False).to_string(),
             "", f"label (k={k}) by label_type:",
             pd.crosstab(res["label_type"], res["label"].fillna("NA")).to_string(),
             "", "empty text posts: " + str(int((res['content_text'].str.strip() == '').sum())),
             "has_text (>=3 words after removing URLs/RT): " + str(int(res["has_text"].sum())),
             "", "wait_h (post -> horizon) quantiles by label_type:",
             res.groupby("label_type")["wait_h"].describe(percentiles=[.5, .9]).round(1).to_string(),
             "", "effective sample size:",
             "  unique horizon bars: " + str(res["hz_time"].nunique()),
             "  trade days: " + str(res["trade_date"].nunique()),
             "clusters: " + str(res["cluster_id"].nunique()),
             "posts in clusters of size>1: " + str(int((res["cluster_size"] > 1).sum())),
             "", "ret_bp describe by label_type:",
             res.groupby("label_type")["ret_bp"].describe().round(1).to_string()]
    if "post_type" in res:
        lines += ["", "post_type:", res["post_type"].value_counts(dropna=False).to_string()]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--posts", help="full_archive_posts 的 parquet/csv;不給就從 Hugging Face 下載")
    ap.add_argument("--tx", default=str(TX_PATH))
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2026-01-01", help="不含")
    ap.add_argument("--k", type=float, default=0.5, help="|z| 門檻")
    ap.add_argument("--max-wait-h", type=float, default=None,
                    help="只保留發文到 horizon ≤ N 小時的貼文 (例如 24 排除週末/連假的長累積報酬)")
    a = ap.parse_args()

    posts = load_posts(a.posts)
    m = (posts["created_at_tpe"] >= a.start) & (posts["created_at_tpe"] < a.end)
    posts = posts[m].reset_index(drop=True)
    tx = load_tx(Path(a.tx))
    res = label_posts(posts, tx, a.k)
    if a.max_wait_h is not None:
        res = res[res["wait_h"] <= a.max_wait_h].reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_parquet(OUT_DIR / "posts_tx_labeled.parquet", index=False)
    res.to_csv(OUT_DIR / "posts_tx_labeled.csv", index=False, encoding="utf-8-sig")
    s = summarize(res, a.k)
    (OUT_DIR / "summary.txt").write_text(s, encoding="utf-8")
    print(s)


if __name__ == "__main__":
    main()
