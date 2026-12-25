# 川普的貼文何時影響市場？

資訊檢索與文字探勘導論 期末專題（第 17 組）。

我們用川普 2025 年的 Truth Social 貼文和台指期 1 分鐘資料，做兩件事：

1. 定義什麼叫「影響市場」，並檢查哪些貼文真的會讓市場大動。
2. 只看貼文文字，用 TF-IDF 加分類器去找出這些貼文。

論文在 [`paper/paper.pdf`](paper/paper.pdf)。這個 repo 放的是重現論文所有數字、表格和圖需要的程式與資料。

## 主要結果

| | 發文後 1 分鐘 \|z\| > 2 的比例 |
|---|---|
| 平常（沒有貼文的對照時點） | 7.2% |
| 不提貿易政策的貼文（673 篇） | 7.1% |
| 提到貿易政策的貼文（128 篇） | 19.5% |

| 模型（樣本外，4–12 月） | ROC-AUC，1 分鐘 | ROC-AUC，5 分鐘 |
|---|---|---|
| 隨機 | 0.50 | 0.50 |
| 關鍵字規則 | 0.52 | 0.57 |
| TF-IDF + 邏輯斯迴歸 | 0.61 | 0.59 |

## 怎麼重現

### 1. 環境

需要 Python 3.10 以上。

```bash
git clone https://github.com/nonoivan1234/irtm-trump-market.git
cd irtm-trump-market
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

畫圖需要中文字型 **Noto Sans CJK TC**；編譯論文需要 **XeLaTeX** 和 **Noto Serif CJK TC**。沒有的話見最下面的「常見問題」。

### 2. 依序執行

全部在 repo 根目錄執行，總共約 5 分鐘。

| 步驟 | 指令 | 時間 | 做什麼 | 產生的檔案 |
|---|---|---|---|---|
| 1 | `python corpus_v2.py` | 約 1 分鐘 | 清理貼文、對齊台指期、標出盤中與獨立貼文 | `out/corpus_v2.parquet` |
| 2 | `python labels_v4.py` | 約 30 秒 | 算每篇貼文和對照時點的報酬、σ、z 分數 | `out/corpus_v4.parquet`、`out/controls_v4.parquet` |
| 3 | `python run_v4.py` | 約 3 分鐘 | 逐月滾動訓練與測試，算所有指標 | `out/v4_results.json`、`out/v4_scores_R*.parquet` |
| 4 | `python make_v4_figures.py` | 幾秒 | 畫論文的三張圖 | `out/paper_figures/` |
| 5 | `python build_paper_tex.py paper` | 約 20 秒 | 把數字填進樣板，編譯論文 | `paper/paper.tex`、`paper/paper.pdf` |

步驟 2 和 3 的輸出（`corpus_v4.parquet`、`controls_v4.parquet`、`v4_results.json`）已經放在 repo 裡。只想改圖或改論文文字的話，可以直接從步驟 4 開始。

### 3. 確認結果一致

跑完步驟 3 後，`out/v4_results.json` 裡的數字應該和論文一致，例如：

```bash
python -c "import json; r=json.load(open('out/v4_results.json')); print(round(r['R1']['models']['邏輯斯迴歸']['auc'],3), round(r['R5']['models']['邏輯斯迴歸']['auc'],3))"
# 0.613 0.586
```

程式裡的隨機種子都是固定的，重跑的結果應該完全相同。

## 檔案說明

```
data/
  posts_2025_raw.parquet   2025 年 6,446 篇 Truth Social 貼文（truth_id、發文時間 UTC、內文、類型）
                           來源：Hugging Face 資料集 Cameronk199/donald-trump-truth-social-posts 的 full_archive_posts，取 2025 年
  tx.parquet               台指期近月 1 分 K（開高低收、成交量、日夜盤），時間為台北時間
out/
  llm_labels.csv           809 篇主樣本的清單（見下方說明）
  corpus_v4.parquet        每篇貼文的報酬、σ、z 分數
  controls_v4.parquet      對照時點的報酬、σ
  v4_results.json          所有實驗結果，論文的數字都從這裡讀
paper/
  paper.tex、paper.pdf     論文
  figures/                 論文用的三張圖
paper_template.tex         論文樣板，數字用 @@名稱@@ 佔位
```

| 程式 | 用途 |
|---|---|
| `build_dataset.py` | 讀台指期資料、切日盤與夜盤（被其他程式引用） |
| `horizon_tx.py` | 查「某個時點之前最後一筆價格」的工具函式（被其他程式引用） |
| `corpus_v2.py` | 步驟 1 |
| `labels_v3.py`、`labels_v4.py` | 步驟 2。`labels_v4.py` 是論文用的 z 分數定義，沿用 `labels_v3.py` 裡找對照時點的程式 |
| `tmlib.py` | 文字處理、TF-IDF、分類器、評估指標 |
| `run_v3.py`、`run_v4.py` | 步驟 3。`run_v4.py` 是論文的實驗，沿用 `run_v3.py` 裡的模型設定與滾動切分 |
| `make_figures.py`、`make_v4_figures.py` | 步驟 4。`make_figures.py` 只提供圖的字型與配色 |
| `build_paper_tex.py` | 步驟 5 |

## 方法摘要

**樣本。** 2025 年有文字的貼文中，只留「發文時台指期在交易」而且「前 30 分鐘沒有其他貼文」的 809 篇；扣掉算不出 z 分數的，剩 801 篇。

**「影響市場」的定義。** 記發文分鐘為 P，c(t) 是時點 t 之前最後一筆 1 分鐘收盤價。

- 報酬：r = (c(P+1+h) − c(P)) / c(P)，h = 1 或 5 分鐘。
- σ：過去 20 個交易日、同一盤別、同一時刻的報酬均方根。
- z = r / σ。|z| > 2 就算影響市場。

**對照時點。** 每篇貼文在前 20 個交易日同一時刻的時點，代表「平常沒有貼文」的情況。

**文字與模型。** 去網址、轉小寫、去停用詞，unigram + bigram，權重 (1 + log tf) × idf。分類器：Multinomial Naive Bayes、kNN、線性 SVM、邏輯斯迴歸。基準：隨機、關鍵字規則。

**切分。** 切分是我們自己依發文時間做的，沒有使用資料集本身的任何分割（標籤來自台指期價格，不是資料集提供的）。照時間、逐月滾動，測試月從 4 月到 12 月各一次：

- 訓練：測試月之前的所有貼文。
- 驗證：3 月到測試月的前一個月，用來選超參數和定判定門檻。
- 測試：該月只預測一次。

詞彙表、idf、分類器都只用訓練資料計算。

## 幾點說明

- **`out/llm_labels.csv` 是什麼。** 專題早期用語言模型替 809 篇主樣本做過分類。論文最後沒有用到那些分類，但程式仍用這個檔案的 `truth_id` 來認出主樣本是哪 809 篇，所以要留著。其他欄位可以忽略。
- **`*_v3.py` 為什麼還在。** `labels_v4.py` 和 `run_v4.py` 直接引用它們裡面的函式。
- **台指期資料。** `data/tx.parquet` 來自永豐 API，請不要外流。
- **資料期間。** 2025/2/3–2/5 的行情缺漏，這幾天的貼文沒有納入。

## 常見問題

**圖裡的中文變成方框。** 沒有裝 Noto Sans CJK TC。Ubuntu：`sudo apt install fonts-noto-cjk`。macOS 和 Windows 請到 Noto CJK 的 GitHub 發布頁下載安裝；字型名稱要是「Noto Sans CJK TC」（Google Fonts 上的「Noto Sans TC」名稱不同，程式認不到）。裝完刪掉 matplotlib 的字型快取（`~/.cache/matplotlib` 或 `~/.matplotlib`）再重跑。

**步驟 5 找不到 xelatex。** 沒裝 LaTeX 的話可以跳過步驟 5，把 `paper/` 整個資料夾上傳到 Overleaf，編譯器選 XeLaTeX。注意步驟 5 才會把新的數字填進 `paper.tex`；只在 Overleaf 上編譯的話，數字是 repo 裡現有的版本。

**想改論文的文字。** 改 `paper_template.tex`，再跑步驟 5。不要直接改 `paper/paper.tex`，它每次都會被覆蓋。
