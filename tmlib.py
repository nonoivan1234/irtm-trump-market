"""
IRTM Final Project v2 — 文字表示法、分類器、評估指標 (run_v2.py 用)

所有需要「學」的東西 (詞彙表、IDF、特徵選擇、分類器、Word2Vec、k-means) 都只在訓練資料上 fit。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from nltk.stem import PorterStemmer
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize
from sklearn.svm import LinearSVC

SEED = 0
TOKEN = re.compile(r"[a-z][a-z']+")
POLICY_RE = (r"\b(?:tariffs?|trade|reciprocal|imports?|exports?|duties|china|chinese|xi|canada|mexico|"
             r"eu|european union|japan|deal)\b")
QUERY = ["tariff", "tariffs", "trade", "china", "deal", "reciprocal", "imports"]   # 事先固定的人工查詢
_stem = PorterStemmer()
_cache: dict = {}
_w2v: dict = {}


def stem(w: str) -> str:
    if w not in _cache:
        _cache[w] = _stem.stem(w)
    return _cache[w]


def add_token_columns(d: pd.DataFrame) -> pd.DataFrame:
    """Ch.2:斷詞 → 小寫 → (去停用詞) → (Porter stemming)。存成以空白分隔的字串。"""
    toks = d["text_clean"].str.lower().apply(TOKEN.findall)
    d["tok_raw"] = toks.apply(" ".join)
    nostop = toks.apply(lambda t: [w for w in t if w not in ENGLISH_STOP_WORDS])
    d["tok_stop"] = nostop.apply(" ".join)
    d["tok_stem"] = nostop.apply(lambda t: " ".join(stem(w) for w in t))
    return d


def vectorizer(weight: str, ngram=(1, 2), min_df=2):
    kw = dict(token_pattern=r"\S+", lowercase=False, ngram_range=ngram, min_df=min_df)
    if weight == "binary":
        return CountVectorizer(binary=True, **kw)
    if weight == "tf":
        return CountVectorizer(**kw)
    if weight == "logtf":
        return TfidfVectorizer(use_idf=False, sublinear_tf=True, **kw)
    if weight == "tfidf":
        return TfidfVectorizer(sublinear_tf=False, **kw)
    if weight == "ltfidf":
        return TfidfVectorizer(sublinear_tf=True, **kw)
    raise ValueError(weight)


# ── Ch.13.5 特徵選擇 ──────────────────────────────────────
def fs_scores(Xb: sp.csr_matrix, y: np.ndarray, method: str) -> np.ndarray:
    """Xb = 詞是否出現 (0/1)。回傳每個詞的分數,越大越該留。"""
    if method == "df":
        return np.asarray(Xb.sum(0)).ravel()
    if method == "chi2":
        return np.nan_to_num(chi2(Xb, y)[0])
    if method == "mi":                       # IIR 式 13.16:詞出現與類別的期望互資訊
        N = Xb.shape[0]
        n1_ = np.asarray(Xb.sum(0)).ravel()
        n11 = np.asarray(Xb[y == 1].sum(0)).ravel()
        n10, n01 = n1_ - n11, y.sum() - n11
        n00 = N - n11 - n10 - n01
        mi = np.zeros(Xb.shape[1])
        for nij, ni, nj in ((n11, n1_, y.sum()), (n10, n1_, N - y.sum()), (n01, N - n1_, y.sum()),
                            (n00, N - n1_, N - y.sum())):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = nij / N * np.log2(N * nij / (ni * nj))
            mi += np.nan_to_num(t)
        return mi
    raise ValueError(method)


# ── 分類器 (回傳分數,越大越像正例;LR/SVM/NB/Rocchio 的 0 是判定邊界) ──────────
def clf_scores(clf: str, hp, Xtr, ytr, Xte) -> np.ndarray:
    if clf == "LR":
        m = LogisticRegression(C=hp, class_weight="balanced", max_iter=3000).fit(Xtr, ytr)
        return m.decision_function(Xte)
    if clf == "SVM":
        m = LinearSVC(C=hp, class_weight="balanced", random_state=SEED, max_iter=20000).fit(Xtr, ytr)
        return m.decision_function(Xte)
    if clf == "MNB":
        m = MultinomialNB(alpha=hp, fit_prior=False).fit(Xtr, ytr)
        lp = m.predict_log_proba(Xte)
        return lp[:, 1] - lp[:, 0]
    if clf == "BNB":
        m = BernoulliNB(alpha=hp, fit_prior=False).fit(Xtr, ytr)
        lp = m.predict_log_proba(Xte)
        return lp[:, 1] - lp[:, 0]
    if clf == "Rocchio":                     # Ch.14:到兩個類別質心的 cosine 差
        A, B = normalize(Xtr), normalize(Xte)
        mu1 = normalize(np.asarray(A[ytr == 1].mean(0)))
        mu0 = normalize(np.asarray(A[ytr == 0].mean(0)))
        return np.asarray(B @ (mu1 - mu0).T).ravel()
    if clf == "kNN":                         # Ch.14:cosine 最近的 k 篇,以相似度加權投票
        A, B = normalize(Xtr), normalize(Xte)
        S = (B @ A.T).toarray()
        k = min(hp, S.shape[1])
        idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
        w = np.take_along_axis(S, idx, 1)
        pos = (ytr[idx] == 1) * w
        return pos.sum(1) / (w.sum(1) + 1e-9) + 1e-9 * w.max(1)
    if clf == "LM":                          # Ch.12:兩個 unigram 語言模型 (Jelinek–Mercer 平滑) 的對數概似比
        c1 = np.asarray(Xtr[ytr == 1].sum(0)).ravel()
        c0 = np.asarray(Xtr[ytr == 0].sum(0)).ravel()
        pc = (c1 + c0 + 1e-9) / (c1 + c0 + 1e-9).sum()
        p1 = (1 - hp) * c1 / max(c1.sum(), 1) + hp * pc
        p0 = (1 - hp) * c0 / max(c0.sum(), 1) + hp * pc
        llr = np.asarray(Xte @ (np.log(p1) - np.log(p0))).ravel()
        return llr / np.maximum(np.asarray(Xte.sum(1)).ravel(), 1)       # 長度正規化
    raise ValueError(clf)


def bm25_scores(Xtr_tf, Xte_tf, q_idx, k1=1.2, b=0.75) -> np.ndarray:
    """Ch.11:Okapi BM25。IDF 與平均文件長度只用訓練資料;q_idx = 查詢詞在詞彙表中的欄位。"""
    N = Xtr_tf.shape[0]
    df = np.asarray((Xtr_tf > 0).sum(0)).ravel()
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1)
    avgdl = Xtr_tf.sum() / N
    dl = np.asarray(Xte_tf.sum(1)).ravel()
    out = np.zeros(Xte_tf.shape[0])
    for j in q_idx:
        tf = Xte_tf[:, j].toarray().ravel()
        out += idf[j] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    return out


def nontext_features(d: pd.DataFrame) -> np.ndarray:
    """非文字基準:發文時段、長度、大寫比例、驚嘆號、貼文類型。"""
    t = d["text_clean"]
    n = t.str.len().clip(lower=1)
    hour = d["P"].dt.hour
    return np.column_stack([np.log(n), t.str.count(r"[A-Z]") / n, t.str.count("!"),
                            (d["post_type"] != "original").astype(float),
                            *[(hour // 3 == k).astype(float) for k in range(8)]])


MARKET_COLS = None


def market_features(d: pd.DataFrame) -> np.ndarray:
    if MARKET_COLS:
        return np.column_stack([d[c].astype(float).fillna(0.0) for c in MARKET_COLS])
    return np.column_stack([np.log1p(d["preabn5"].fillna(1)), np.log1p(d["preabn30"].fillna(1)),
                            (d["session"] == "night").astype(float)])


def label_onehot(tr: pd.DataFrame, te: pd.DataFrame):
    f = lambda d: pd.DataFrame({"cat": d["cat"], "trade": d["trade"], "new": d["new_action"].astype(str),  # noqa: E731
                                "china": d["china"].astype(str),
                                "ctry": np.minimum(d["n_countries"], 2).astype(str)})
    enc = OneHotEncoder(handle_unknown="ignore").fit(f(tr))
    return enc.transform(f(tr)).tocsr(), enc.transform(f(te)).tocsr()


def w2v_docvecs(corpus_tokens, tr_tokens, te_tokens, dim=100):
    """Ch.12 補充:Word2Vec (skip-gram) 只用訓練期之前的貼文訓練;文件向量 = 詞向量平均。"""
    from gensim.models import Word2Vec
    m = Word2Vec([s.split() for s in corpus_tokens], vector_size=dim, window=5, min_count=3, sg=1, epochs=15,
                 seed=SEED, workers=1)

    def vec(s):
        v = [m.wv[w] for w in s.split() if w in m.wv]
        return np.mean(v, 0) if v else np.zeros(dim)
    return np.vstack([vec(s) for s in tr_tokens]), np.vstack([vec(s) for s in te_tokens]), m


def model_scores(cfg: dict, tr: pd.DataFrame, ytr: np.ndarray, te: pd.DataFrame, past: pd.DataFrame) -> np.ndarray:
    """一個設定 → 測試貼文的分數。past = 測試月之前的所有貼文 (不含標籤),給 Word2Vec 用。"""
    kind = cfg["kind"]
    rng = np.random.default_rng(SEED)
    if kind == "random":
        return rng.random(len(te))
    if kind == "keyword":
        return te["text_clean"].str.lower().str.contains(POLICY_RE, regex=True).values + 1e-6 * rng.random(len(te))
    if kind == "nontext":
        sc = StandardScaler().fit(nontext_features(tr))
        return clf_scores("LR", 1.0, sc.transform(nontext_features(tr)), ytr, sc.transform(nontext_features(te)))
    if kind == "market":                     # 市場狀態基準:發文「前」5、30 分鐘的異常波動 + 盤別
        sc = StandardScaler().fit(market_features(tr))
        return clf_scores("LR", 1.0, sc.transform(market_features(tr)), ytr, sc.transform(market_features(te)))
    if kind == "labels":
        A, B = label_onehot(tr, te)
        return clf_scores("LR", cfg["hp"], A, ytr, B)
    if kind == "w2v":
        key = (len(past), len(tr), len(te), int(te.index[0]))
        if key not in _w2v:
            _w2v[key] = w2v_docvecs(past["tok_stop"], tr["tok_stop"], te["tok_stop"])[:2]
        A, B = _w2v[key]
        sc = StandardScaler().fit(A)
        return clf_scores("LR", cfg["hp"], sc.transform(A), ytr, sc.transform(B))
    col = "tok_" + cfg.get("prep", "stop")
    if kind == "bm25":
        v = vectorizer("tf", (1, 1)).fit(tr[col])
        Xtr, Xte = v.transform(tr[col]), v.transform(te[col])
        if cfg["query"] == "manual":
            q = [v.vocabulary_[w] for w in ([stem(w) for w in QUERY] if cfg.get("prep") == "stem" else QUERY)
                 if w in v.vocabulary_]
        else:                                # 以訓練資料 chi2 最高、且偏向正例的 20 個詞當查詢
            Xb = (Xtr > 0).astype(int)
            s = fs_scores(Xb, ytr, "chi2")
            rate1 = np.asarray(Xb[ytr == 1].mean(0)).ravel()
            rate0 = np.asarray(Xb[ytr == 0].mean(0)).ravel()
            s[rate1 <= rate0] = -1
            q = list(np.argsort(-s)[:20])
        return bm25_scores(Xtr, Xte, sorted(set(q))) + 1e-6 * rng.random(len(te))
    v = vectorizer(cfg.get("weight", "ltfidf"), cfg.get("ngram", (1, 2))).fit(tr[col])
    Xtr, Xte = v.transform(tr[col]), v.transform(te[col])
    if cfg.get("fs"):
        s = fs_scores((Xtr > 0).astype(int), ytr, cfg["fs"])
        keep = np.argsort(-s)[:cfg["k"]]
        Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    if kind == "kmeans":                     # Ch.16:訓練期分群,分數 = 該群在訓練期的正例比例 (平滑)
        km = KMeans(cfg["hp"], n_init=5, random_state=SEED).fit(Xtr)
        ctr, cte = km.labels_, km.predict(Xte)
        rate = np.array([(ytr[ctr == c].sum() + ytr.mean()) / ((ctr == c).sum() + 1) for c in range(cfg["hp"])])
        return rate[cte] + 1e-6 * rng.random(len(te))
    if kind == "text+market":
        sc = StandardScaler().fit(market_features(tr))
        Xtr = sp.hstack([Xtr, sp.csr_matrix(sc.transform(market_features(tr)))]).tocsr()
        Xte = sp.hstack([Xte, sp.csr_matrix(sc.transform(market_features(te)))]).tocsr()
    if kind == "text+labels":
        A, B = label_onehot(tr, te)
        Xtr, Xte = sp.hstack([Xtr, A]).tocsr(), sp.hstack([Xte, B]).tocsr()
    return clf_scores(cfg["clf"], cfg["hp"], Xtr, ytr, Xte)


# ── 評估 (Ch.8) ───────────────────────────────────────────
def auc(y, s) -> float:
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def avg_prec(y, s) -> float:
    y = np.asarray(y)[np.argsort(-np.asarray(s), kind="stable")]
    if y.sum() == 0:
        return np.nan
    hits = np.cumsum(y)
    return float((hits / np.arange(1, len(y) + 1))[y == 1].mean())


def prf(y, flag) -> dict:
    y, flag = np.asarray(y, bool), np.asarray(flag, bool)
    tp, fp, fn, tn = (y & flag).sum(), (~y & flag).sum(), (y & ~flag).sum(), (~y & ~flag).sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return dict(precision=float(p), recall=float(r), f1=float(2 * p * r / (p + r)) if p + r else 0.0,
                acc=float((tp + tn) / len(y)), mcc=float((tp * tn - fp * fn) / den) if den else 0.0,
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


def interp11(y, s) -> list:
    """11 點內插 precision (IIR 8.4)。"""
    y = np.asarray(y)[np.argsort(-np.asarray(s), kind="stable")]
    hits = np.cumsum(y)
    prec, rec = hits / np.arange(1, len(y) + 1), hits / max(y.sum(), 1)
    return [float(prec[rec >= r].max()) if (rec >= r).any() else 0.0 for r in np.linspace(0, 1, 11)]


def per_day(y, s, days, min_posts=3) -> dict:
    """把每個交易日當成一個查詢:MAP、P@1、R-precision (只算至少 min_posts 篇且有正例的日子)。"""
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(s), "d": np.asarray(days)})
    ap, p1, rp, base = [], [], [], []
    for _, g in df.groupby("d"):
        if len(g) < min_posts or g["y"].sum() == 0:
            continue
        g = g.sort_values("s", ascending=False)
        R = int(g["y"].sum())
        ap.append(avg_prec(g["y"].values, g["s"].values))
        p1.append(g["y"].iloc[0])
        rp.append(g["y"].iloc[:R].mean())
        base.append(g["y"].mean())
    return dict(days=len(ap), map=float(np.mean(ap)), p1=float(np.mean(p1)), rprec=float(np.mean(rp)),
                base=float(np.mean(base))) if ap else dict(days=0, map=np.nan, p1=np.nan, rprec=np.nan, base=np.nan)


def day_boot(days, n=1000, seed=SEED):
    """交易日 block bootstrap 的索引產生器。"""
    rng = np.random.default_rng(seed)
    days = np.asarray(days)
    uniq = np.unique(days)
    by = [np.flatnonzero(days == u) for u in uniq]
    for _ in range(n):
        yield np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))])


def boot_ci(fn, days, n=1000):
    v = np.array([fn(idx) for idx in day_boot(days, n)], float)
    v = v[~np.isnan(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def paired_p(fn_a, fn_b, days, n=2000) -> float:
    """paired bootstrap:A − B ≤ 0 的比例 (單尾)。"""
    d = np.array([fn_a(i) - fn_b(i) for i in day_boot(days, n)], float)
    d = d[~np.isnan(d)]
    return float(max((d <= 0).mean(), 1 / n))
