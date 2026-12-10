# Selina 果蠅導航訓練比較

**賽道 A 首選上游正式 PPO。** 在這次五個模型、相同三個新種子的對照中，它是唯一完成整條賽道的模型。標準左、右、S 彎的歷史比較則以 Selina 多地圖 PPO 的 7/9 最高。兩個 checkpoint 都保留在 `models/`。[上游正式 PPO](../models/ppo_flymaze_mvp.zip) · [Selina 多地圖 PPO](../models/selina_multitask_ppo.zip)

## 比對範圍

2026-12-10 以 `git ls-remote --heads origin` 核對 GitHub。遠端列出 `master`、`daniel/work` 和 `feature/selina-map`，沒有名為 `main` 的分支。`git ls-remote --symref origin HEAD` 指向 `master`。本報告的上游基準固定為 `79a23b5dd757236e56acb5a0cc29826cedbad6a9`，本機比較範圍包含 `feature/selina-map` 的提交 `907befc` 及工作樹變更。[GitHub 基準提交](https://github.com/ShiYu0318/GDG_FlyMaze/tree/79a23b5dd757236e56acb5a0cc29826cedbad6a9)

| 範圍 | 相對於上游的變更 |
|---|---|
| 已提交到 Selina 分支 | 將 JSON 地圖驗證、轉換與地圖編輯器整合進原始碼；擴充地圖註冊，加入左彎、右彎、S 彎範例、編輯器操作說明及測試。上游本來就有 A、B 的 JSON 與擴充 ZIP。 |
| 先前本機變更 | A 的時限由 14 秒改為 35 秒，B 由 14 秒改為 70 秒；同步更新測試、說明與安裝 ZIP。 |
| 這次實作 | 新增 [示範回放 SAC](../src/flymaze/demo_sac.py) 及[分批取樣測試](../tests/unit/test_demo_sac.py)。產出的示範、模型、計時和逐回合紀錄放在本機 `artifacts/demo-replay-a/`。 |

## 試過哪些方法

不同地圖、時限和種子分開報告。成功指頭部或實體左右前足接觸食物。保留直線圖只作最終回歸驗證，選模依據為訓練地圖的評估。

| 方法 | 測到的結果 | 解讀 |
|---|---|---|
| 短版多地圖模仿與 PPO | 標準左、右、S 彎各 0/3 | 初步模型能跑通流程，轉彎圖尚未通關。 |
| 上游正式多地圖 PPO | 標準左、右、S 彎各 2/3，合計 6/9 | 使用專家示範預訓練、PPO 微調及示範複習。 |
| Selina 完整多地圖 PPO | 同一批種子下左 2/3、右 2/3、S 彎 3/3，合計 7/9 | 在這三張標準圖的既有比較中最高；S 彎多成功一回合。 |
| A、B 增加時限；各訓練三輪模仿與修正 | 既有 PPO 在兩張延時賽道各 0/3；各自的三版新模型也都各 0/3 | 碰牆後的停滯使延長時限未能帶來通關。 |
| 全程 PPO／反向課程 PPO／反向課程 SAC | A 圖每組 2,048 筆，各 0/3。並行訓練分別耗時 517、531、532 秒 | SAC 超時時平均剩 60.9 mm，仍未完成。 |
| 使用位置與路線的示範控制器 | 五張自訂圖各 3/3，共 15/15，零碰牆步數 | 提供可行的物理軌跡；學習模型推論時僅取得七維感測。 |

前次評估的本機原始資料見 多地圖訓練 `artifacts/ppo-multitask-2026-12-10/training_report.json`、延長時限測試 `artifacts/timeout-review-2026-12-10/probe.json` 和 2,048 筆對照 `artifacts/curriculum-a-2026-12-10/comparison.json`。

## 本次等時對照

使用 Python 3.12、FlyGym 2.1.1 和 CPU PyTorch。兩組 SAC 都從隨機權重開始，以種子 7 在 A 圖的原始起點探索。網路為兩層各 64 單元、學習率 0.0003、線上回放容量 20,000、暖身 64 步，每次更新 64 筆。兩組各有 360 秒牆鐘時間，包含環境建立與示範錄製；匯入依賴、最終評估另計。並行執行時會共享 CPU。固定時間的設計使兩組收集的步數可能不同。

示範組從中央和左右各偏移 1 mm 的起點錄製三回合。只保留成功軌跡，逐步記錄七維感測、對稱化動作、下一步感測、獎勵及終止／超時。每次更新從獨立示範庫和自主經驗庫各取 32 筆，讓成功經驗持續參與訓練。控制組從自主經驗庫取全部 64 筆。採用的混合取樣概念參考 [Ball 等人的 RLPD 論文](https://proceedings.mlr.press/v202/ball23a.html)。

### 重跑

在專案根目錄的 Ubuntu 終端機執行以下指令。請使用新的輸出目錄；同名目錄已存在時程式會停止。若要比較耗時，兩組使用相同的硬體和程序配置。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m flymaze.demo_sac --map maps/custom_race_a.json --seconds 360 --output artifacts/repeat-demo --demonstrations
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m flymaze.demo_sac --map maps/custom_race_a.json --seconds 360 --output artifacts/repeat-control
```

評估時重新載入 checkpoint，從原始起點完整跑 35 秒上限。以下兩條指令分別適用於 SAC 和上游 PPO。

```bash
uv run --frozen python -m flymaze.demo_sac --map maps/custom_race_a.json --evaluate artifacts/repeat-demo/model.zip --seeds 31 32 33
FLYMAZE_MAP_FILE="$PWD/maps/custom_race_a.json" uv run --frozen flymaze evaluate-ppo --model-path models/ppo_flymaze_mvp.zip --map-id custom_race_a --seeds 31 32 33
```

### 訓練成本

| 組別 | 訓練總耗時 | 其中錄製示範 | 示範步數 | 自主探索步數 | 梯度更新次數 |
|---|---:|---:|---:|---:|---:|
| SAC | 360.6 秒 | 0 秒 | 0 | 548 | 483 |
| SAC 加示範回放 | 360.2 秒 | 233.8 秒 | 440 | 157 | 92 |

三段示範分別用了 145、148、147 步，全部由頭部實際接觸食物完成。示範組把近 65% 的預算用於錄製，剩餘約 126 秒用於建立模型及線上學習。這次測的是首次從零錄製的成本。預先備好示範時的效益需另行量測。示範組訓練紀錄 `artifacts/demo-replay-a/demo/training.json` · 控制組訓練紀錄 `artifacts/demo-replay-a/control/training.json`

### 從原始起點評估與保留模型

所有模型重新載入後，以確定性動作在同一版本的 A 圖評估，種子為 31、32、33。上游 checkpoint 的 Git blob 與基準提交相同，模型比較共用 Selina 分支的地圖載入器與 35 秒時限。牆接觸步數為三回合加總，剩餘路程為三回合結束時的平均。依實際接觸食物次數排名。從啟動兩組訓練至最後一份回合紀錄寫完約 **10 分 39 秒**，含並行評估，不含撰寫程式與報告。

| 模型 | 成功回合 | 超時 | 接觸牆壁步數 | 平均剩餘路程 |
|---|---:|---:|---:|---:|
| 上游正式多地圖 PPO | **1/3** | 2 | 323 | 32.6 mm |
| Selina 多地圖 PPO | 0/3 | 3 | 844 | 51.2 mm |
| 先前的反向課程 SAC | 0/3 | 3 | 945 | 60.1 mm |
| 本次 SAC 控制組 | 0/3 | 3 | 939 | 61.1 mm |
| 本次 SAC 加示範回放 | 0/3 | 3 | 918 | 60.6 mm |

上游模型在種子 31 以右前足接觸食物，用時 12.8 個模擬秒，該回合零碰牆；五個模型共 15 回合均未跌倒。示範組比控制組少了 21 個碰牆步數，成功次數仍相同。這是單一訓練種子、三個評估種子的短預算實驗，尚無證據顯示示範回放能提升完整賽道通關率。本機逐組比較 `artifacts/demo-replay-a/comparison.json`

上游模型沿用原檔，Selina 多地圖 PPO 已從實驗輸出複製到獨立檔案。兩個保留模型均已驗證 SHA-256。新 SAC 模型存於本機 `artifacts/demo-replay-a/demo/model.zip`，對照模型存於 `control/model.zip`（同一實驗目錄）。回歸測試通過 100 項及 19 個子測試；另已通過新模組型別檢查、回放取樣測試、鎖檔檢查及 wheel／sdist 建置。[保留模型校驗碼](../models/SHA256SUMS)
