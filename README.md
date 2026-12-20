# tiny-judges

**問題：資料標註能不能大部分交給 9B 的小模型，只把「它沒把握的」交給大模型？**

全部在本機跑（Ollama on Apple Silicon），不呼叫雲端 API。

## 結論

在 40 筆手標的 app 評論（`gold.json`，8 類）上，用固定的 schema：

| 做法 | 正確 | 大模型看了幾筆 | 時間 |
|---|---|---|---|
| 1. nimble（9B），只給類別名稱 | 36/40 | 0 | 2.6s |
| 2. nimble，每個類別加一句說明 | 39/40 | 0 | 4.8s |
| 3a. 2 + p < 0.7 交給 qwen3.6（35B） | 40/40 | 1 | +0.9s |
| **3b. 2 + p < 0.9 交給 qwen3.6** | **40/40** | **3** | +0.4s |
| 4. qwen3.6 全部自己標（參考） | 40/40 | 40 | 4.7s |

做法 2 依信心分段：

| nimble 的 p | 正確 |
|---|---|
| ≥ 0.9 | 37/37 |
| 0.7 – 0.9 | 2/2 |
| < 0.7 | 0/1 |

1. **小模型的機率有校準。** p ≥ 0.9 時一筆都沒錯，唯一錯的那筆 p 只有 0.51
   （「搜尋找不到我剛建立的項目」：nimble 判 ui_ux，我標 bug）。
   所以 p 可以當「要不要交給大模型」的開關。
2. **類別說明比換模型更有效。** 同一個 9B 模型，每類加一句「跟其他類別怎麼區分」，
   從 36 → 39。
3. **在這個規模，cascade 不省時間。** qwen3.6 自己標 40 筆只要 4.7 秒，跟 nimble 差不多。
   cascade 的價值在資料量大、或大模型更慢、更貴的時候：大模型只需要看 3/40 = 7.5%。
   這組資料還太小，沒辦法證明這一點。

### 讓大模型自己設計 schema

qwen3.6 讀 N 筆樣本，自己設計類別，nimble 依這套類別標全部資料。因為類別跟我的不同，
這裡用 purity 評分：把每個預測類別對應到它最常一起出現的手標類別，再算正確數。

| 樣本數 | seed 0 | seed 1 |
|---|---|---|
| 15 | 29/40（5 類） | 35/40（6 類） |
| 40 | 35/40（7 類） | 36/40（6 類） |

樣本少時，結果很看抽到哪些（29 和 35 差很多）。就算樣本夠，自動設計的 schema（35–36）
還是不如人寫的（39–40）。**schema 才是瓶頸，標註模型不是。**

## 方法

```
qwen3.6 讀樣本 ──> 設計 schema（類別 + 每類一句說明）
                        │
nimble 對每一筆打分 ──> 每個類別的機率
                        │
              p ≥ 0.9 ──> 直接採用
              p < 0.9 ──> 交給 qwen3.6 重標（輸出不在 schema 內就保留 nimble 的答案）
```

`labels.json` 是 `label.py` 對 `data.txt` 的完整輸出：qwen3.6 設計了 7 類，
40 筆裡有 7 筆低於門檻、交給了 qwen3.6。

## 另一個用途：`guard.py`

同一招用在安全判斷：Claude Code 的 PreToolUse hook，讓 4B 的 `tev1` 在每個 Bash 指令執行前
判斷 allow / ask user / deny（設定在 `.claude/settings.json`）。

設計上 **小模型只能讓權限變得更嚴**：

- 判 `allow` 時不會跳過任何確認，交回 Claude Code 原本的權限流程。
- Ollama 掛掉或輸出異常時也一樣，交回原本流程。

所以被 prompt injection 騙出一個 `allow`，也不會少掉任何原本會出現的確認。

## 上游改版：從 logprobs 換到 decision API

第一版（2026-10）是自己組 Qwen chat template，system prompt 照抄
bespokelabs/Bespoke-Nimble-9B 的 `parallel_schema.py`，再從 `/api/generate` 拿第一個 token 的
top-20 logprobs，只在候選代碼上做 softmax。

到了 Ollama 0.40，`nimble`、`tev1` 被歸類成 decision 模型，`/api/generate` 直接回
`does not support generate`，而新 API 沒有文件。我從 `ollama run --help` 找到新的
`--ask/--choice` 參數，看 server log 確認它打的是 `POST /v1/systemone`，
再照錯誤訊息一步步試出 request 格式：

```json
{"model": "nimble", "state": "<要分類的文字>",
 "questions": {"<field>": {"type": "choice", "instructions": "<問題>",
                           "criteria": {"<label>": "<說明或 null>"}}}}
```

回傳的是每個類別的完整機率，不再受 top-20 的限制。移植後重跑，結果跟 10 月一致
（39/40、37/37、cascade 40/40，大模型只看 3 筆）。第一版裡的「隨手 prompt」對照組
（自己寫 prompt 給 `/api/generate`）在新 API 下已經沒辦法重現，所以拿掉了。

## 限制

- gold 只有 40 筆，由我自己標，類別分布不平均（bug 10 筆，other 1 筆）；有 8 筆標了
  可接受的第二答案（`also`）。
- 固定 schema 的數字是單次執行。schema 設計那組只跑了 2 個 seed，而且結果差很多，
  要下結論需要更多次。
- 時間是在模型已經載入的狀態下量的，不含冷啟動。
- 資料是我寫的模擬評論，不是真實使用者資料。

## 執行

需要 Ollama ≥ 0.40 與三個模型：`nimble`（Bespoke-Nimble-9B）、`tev1:4b`、`qwen3.6:35b-mlx`。
只用 Python 標準函式庫。

```bash
python3 play.py      # 6 個 demo + self-check
python3 label.py     # 標註 data.txt，輸出 labels.json
python3 eval.py      # 跟 gold.json 比較所有做法
```
