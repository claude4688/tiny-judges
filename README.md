# tiny-judges

**問題：資料標註能不能大部分交給 9B 的小模型，只把「它沒把握的」交給大模型？**

全部在本機跑（Ollama on Apple Silicon），不呼叫雲端 API。

## 結論

在 40 筆手標的 app 評論（`gold.json`，8 類）上：

| 做法 | 正確 | 大模型看了幾筆 |
|---|---|---|
| nimble（9B）單獨標 | 39/40 | 0 |
| 其中 nimble 信心 p ≥ 0.9 的部分 | 37/37 | 0 |
| **cascade：p < 0.9 才交給 qwen3.6（35B）** | **40/40** | **3** |

重點不是 39 還是 40，而是 **小模型的機率是有校準的**：p ≥ 0.9 時一筆都沒錯，
所以 p 可以當「要不要升級給大模型」的開關。大模型只需要看 3/40 = 7.5% 的資料。

## 方法

```
qwen3.6 讀樣本 ──> 設計 schema（類別 + 每類一句說明）
                        │
nimble 對每一筆打分 ──> 每個類別的機率（logprobs，只在候選代碼上做 softmax）
                        │
              p ≥ 0.9 ──> 直接採用
              p < 0.9 ──> 交給 qwen3.6 重標（輸出不在 schema 內就保留 nimble 的答案）
```

`eval.py` 用同一份 gold 比較了這些變因：

1. 最早的隨手 prompt
2. 改用 Nimble 訓練時的官方 prompt，只給類別名稱
3. 官方 prompt + 每個類別的一句說明
4. 3 + 低信心交給 qwen3.6（門檻 0.7 / 0.9）
5. qwen3.6 全部自己標（參考上限）
6. 讓 qwen3.6 從 15 / 40 筆樣本自己設計 schema，再用 purity 跟手標比

過程中的兩個發現：

- **prompt 要對齊模型訓練時的格式。** Nimble 的 Ollama template 只有 `{{ .Prompt }}`，
  所以 `play.py` 自己組 Qwen chat template，system prompt 照抄
  bespokelabs/Bespoke-Nimble-9B 的 `parallel_schema.py`。
- **每個類別帶一句「跟其他類別怎麼區分」的說明。** 變因 2 和 3 的差別就在這裡，
  qwen3.6 設計 schema 時也被要求寫出這句。

`labels.json` 是 `label.py` 對 `data.txt` 的完整輸出：schema 由 qwen3.6 自己設計（6 類），
40 筆裡有 8 筆低於門檻、交給了 qwen3.6。

## 另一個用途：`guard.py`

同一招用在安全判斷：Claude Code 的 PreToolUse hook，讓 4B 的 `tev1` 在每個 Bash 指令執行前
判斷 allow / ask user / deny（設定在 `.claude/settings.json`）。

設計上 **小模型只能讓權限變得更嚴**：

- 判 `allow` 時不會跳過任何確認，交回 Claude Code 原本的權限流程。
- Ollama 掛掉或輸出異常時也一樣，交回原本流程。

所以被 prompt injection 騙出一個 `allow`，也不會少掉任何原本會出現的確認。

## 限制

- gold 只有 40 筆，由我自己標，類別分布不平均（bug 10 筆，other 1 筆）；有 8 筆標了可接受的第二答案（`also`）。
- 數字是單次執行，沒有跑多個 seed。
- logprobs 只取 Ollama 的 top 20；不在 top 20 的候選算 0。在 temperature 0、
  贏家明顯時影響不大，類別一多就要注意。
- 資料是我寫的模擬評論，不是真實使用者資料。

## 執行

需要 Ollama 與三個模型：`nimble`（Bespoke-Nimble-9B）、`tev1:4b`、`qwen3.6:35b-mlx`。
只用 Python 標準函式庫。

```bash
python3 play.py      # 6 個 demo + self-check
python3 label.py     # 標註 data.txt，輸出 labels.json
python3 eval.py      # 跟 gold.json 比較所有變因
```

> **相容性：** 結果是 2026-10 用當時的 Ollama 測的。Ollama 0.40.x 把 `nimble`、`tev1`
> 歸類為 decision 模型，`/api/generate` 會回 `does not support generate`，
> 要改用新的 decision API 才能重跑。
