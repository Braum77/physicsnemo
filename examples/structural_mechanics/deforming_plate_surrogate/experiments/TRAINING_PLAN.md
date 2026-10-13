# 訓練改善計畫（清單）

目標：在 deforming plate 上把 GeoTransolver 跟 MeshGraphNet 的預測做得更準。
每一項做完就勾掉，過程、指令、結果都記在 [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)。

> **狀態（2026-10-13）：全部完成。** 最終模型 = F1b（test 位移 18.44% / 中位數 11.02%，baseline 21.77%）；結果整理在 `DEFORMING_PLATE_REPRODUCTION.md` Part 6 跟 notebook Part 5。

## 規則

- **基準（baseline）**：目前的完整資料集模型（1,000 筆訓練、60 epoch），結果在 `data_full/compare_vtu/`。
- **一次只改一件事**，跟 baseline（或上一個勝出的設定）比，才知道改善來自哪裡。
- **比較一律用最後一個 epoch 的 checkpoint**（G5 發現用 val/MSE 選的最佳 checkpoint 跟相對 L2 誤差不一致）。
- **用 validation 選、用 test 報**：決定要不要保留某個改動只看 val（100 筆）；test（100 筆）只拿來報告最後結果，不拿來挑模型。
- 每個實驗的輸出放在 `experiments/<id>/`（訓練資料夾、metrics），不覆蓋 baseline。
- 主要指標：板節點的相對 L2 誤差（%）位移 `disp` 跟 `stress_vm`（平均、中位數），加上整個 split 合併算的 R²。

## 準備工作

- [x] **P1** `export_pred_vtu.py` 加 `--no_vtu`（只算 metrics，不寫 VTU，快很多）、`--out_dir`，並在輸出加上每個 split 合併的 R²
- [x] **P2** `train.py`：每次驗證如果 val/MSE 創新低，就另外存一份 `checkpoints/best/`（之後一律用最佳 checkpoint，而不是最後一個 epoch）
- [x] **P3** baseline 的 val / test 指標（含 R²）重新算一次，當比較基準

## GeoTransolver（問題：泛化落差，train 12% / test 22%）

- [x] **G1** 不重新訓練：用驗證誤差最低的 checkpoint（epoch 35/40 附近）取代最後一個 epoch → **無實質改善**（val 位移 23.85 → 23.62%）
- [x] **G2** 資料：訓練集從 1,000 筆加到全部 1,200 筆 → **些微改善，保留**（val 位移 23.85 → 23.41%、應力 31.23 → 30.70%）
- [x] **G3** 特徵：每個節點加「到固定端的距離」、「到致動器的距離」兩個 static feature → **小幅改善，保留**（val 位移 23.85 → 22.47%、應力 31.23 → 29.85%）
- [x] **G4** 目標尺度化：模型輸出的位置殘差跟應力都乘上致動器行程長度 → **小幅改善，F1 採用**（epoch 60：val 位移 23.85 → 22.67%、中位數 18.24 → 15.76%；一開始用 best checkpoint 誤判為好壞參半，見紀錄）
- [x] **G5** 硬約束：固定端位移強制為 0；致動器（剛體）位置直接用已知軌跡 → **精度不變**（val 位移 23.85 → 24.21%），但保證物理一致、零成本，**F1 採用**
- [x] **G6** 資料增強：訓練資料對 y 方向鏡射 → **變差，不採用**（val 位移 23.85 → 26.38%）：對 y=0 鏡射的副本落在測試資料不會出現的區域，正規化的 y 標準差變兩倍；改成對板中線鏡射可以重試
- [x] **G7** 正則化：dropout + 較大的 weight decay → **些微改善**（val 位移 23.85 → 23.45%、應力 31.23 → 30.41%），在雜訊範圍內；另訓練 F1b = F1 + G7 比較

## MeshGraphNet（問題：欠擬合，train 跟 test 都 50%）

- [x] **M1** 加大感受範圍跟容量：message passing 15 → 30 步、hidden 128 → 256 → **沒有改善**（參數 ×7.7，train 50 → 45%，val 49.7 → 50.6%）；瓶頸在架構（局部 message passing），不在容量

## 收尾

- [x] **F1** 把 G2~G7 裡在 val 上有改善的項目合在一起，訓練最終的 GeoTransolver → F1 = G2+G3+G4+G5（val 位移 20.94%），**F1b = F1 + G7 最好，選為最終模型**（val 位移 23.85 → 20.39%、應力 31.23 → 27.99%；test 位移 21.77 → 18.44%）
- [x] **F2** 最終模型匯出完整 VTU、R² 圖、柱狀圖、動圖，跟 baseline 比較 → `data_full/compare_vtu/predict_geotransolver_final/`、`r2_scatter_geotransolver_final.png`、柱狀圖（綠色）、前 20 筆 test 動圖、`experiments/experiments_*.png`
- [x] **F3** — 更新 `DEFORMING_PLATE_REPRODUCTION.md` 跟 notebook
