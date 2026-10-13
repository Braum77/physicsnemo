# 實驗紀錄

對應 [TRAINING_PLAN.md](TRAINING_PLAN.md)。每一筆紀錄：目的、改了什麼、指令、花多久、結果、結論。
指標都是板節點（`node_type ≠ 1`）、全部 50 個預測 frame：相對 L2 誤差 `100 × ‖pred − true‖ / ‖true‖`（每筆 run 算一次，再取平均 / 中位數），以及整個 split 所有點合併算的 R²。

硬體：RTX 4060 Ti 8 GB，Windows，PhysicsNeMo editable install（`.venv`）。

---

## P1–P3 準備工作（2026-10-12）

**P1 — `export_pred_vtu.py`**：加了 `--no_vtu`（只算指標、不寫 VTU；每個模型 val + test 約 1 分鐘，寫完整 VTU 要約 15 分鐘）跟 `--compare_dir`（輸出位置），並多輸出 `summary_<model>.json`：每個 split 的平均 / 中位數相對 L2 誤差，以及 split 內所有板節點、所有 frame 合併算的 R²。
驗證：baseline 的 test R² 跟 `plot_r2_scatter.py` 畫出來的完全一致（GeoTransolver 0.9417 / 0.8514、MeshGraphNet 0.6660 / 0.5546）。

**P2 — `train.py`**：每次驗證如果 val/MSE 創新低，就把模型存到 `checkpoints/best/`（取代上一個最佳），並寫 `best.json`（epoch、val/MSE）。`export_pred_vtu.py` 有 `best/` 就預設用它。用 3 epoch 的小測試確認每次創新低都會覆蓋、export 會選到它。

**P3 — baseline 指標**（`experiments/baseline/`，60 epoch 最後一個 checkpoint）：

```
python post_processing/export_pred_vtu.py --run_dir outputs_<model> --splits val,test --no_vtu --compare_dir experiments/baseline
```

| 模型 | split | disp 平均 / 中位數 (%) | disp R² | stress 平均 / 中位數 (%) | stress R² |
|---|---|---|---|---|---|
| GeoTransolver | val | 23.85 / 18.24 | 0.9420 | 31.23 / 27.90 | 0.6731 |
| GeoTransolver | test | 21.77 / 14.63 | 0.9417 | 29.59 / 26.46 | 0.8514 |
| MeshGraphNet | val | 49.74 / 43.10 | 0.7295 | 50.65 / 45.47 | 0.4636 |
| MeshGraphNet | test | 50.45 / 41.20 | 0.6660 | 50.67 / 44.15 | 0.5546 |

之後的實驗都跟這張表比（選擇看 val，報告看 test）。

---

## G1 — 用驗證最佳的 checkpoint（不重新訓練）

**目的**：baseline 用的是最後一個 epoch（60），TensorBoard 的 val/MSE 最低在 epoch 38。換成比較早的 checkpoint 會不會更好？

**做法**：baseline 每 5 epoch 存一次，12 個 checkpoint 都在 val 上算指標（約 10 分鐘）。

```
python post_processing/export_pred_vtu.py --run_dir outputs_geotransolver --ckpt outputs_geotransolver/checkpoints/GeoTransolverOneShot.0.<epoch>.mdlus --splits val --no_vtu --compare_dir experiments/G1/epoch_<epoch>
```

**結果（val，100 筆）**：

| epoch | disp 平均 / 中位數 (%) | disp R² | stress 平均 (%) | stress R² |
|---|---|---|---|---|
| 5 | 39.46 / 34.35 | 0.8768 | 47.87 | 0.5215 |
| 20 | 28.88 / 24.36 | 0.9243 | 38.20 | 0.6063 |
| 30 | 27.27 / 21.48 | 0.9174 | 34.63 | 0.6411 |
| 35 | 24.23 / **17.50** | 0.9395 | 34.00 | 0.6506 |
| 40 | 25.49 / 20.50 | 0.9259 | 32.67 | 0.6612 |
| 45 | 25.05 / 18.83 | 0.9420 | 32.34 | 0.6641 |
| 50 | **23.62** / 18.17 | **0.9445** | 31.74 | 0.6672 |
| 55 | 24.09 / 18.13 | 0.9384 | 31.29 | 0.6728 |
| 60（baseline） | 23.85 / 18.24 | 0.9420 | **31.23** | **0.6731** |

**結論**：**沒有實質改善**。最好的 epoch 50 跟最後一個 epoch 只差 0.2 個百分點的位移誤差，應力反而是最後一個 epoch 最好。cosine 學習率排程在最後幾個 epoch 學習率已經很小，模型本來就停在最佳附近；TensorBoard 的 val/MSE（正規化後的位置 + 應力合在一起）最低點（epoch 38）跟相對 L2 誤差最低點也不一致。之後的實驗仍然用 P2 的「val/MSE 最低」checkpoint，但不期待它帶來多少改善。不併入最終設定。

---

## 暫停（2026-10-12）：M1、G2、G3 訓練中途停止

使用者要求先暫停。三個訓練都停在中途，已存的 checkpoint 保留，**用同一個指令重跑就會從最後一個 checkpoint 接續**（`train.py` 會自動載入 `checkpoints/` 裡最新的 `checkpoint.0.<epoch>.pt`）：

| 實驗 | 停在 | 接續點 | 目前最佳 val/MSE（`checkpoints/best/best.json`） |
|---|---|---|---|
| M1（MGN 30 步、hidden 256，18.2 M 參數） | epoch 15/60 | epoch 15 | 0.00768（epoch 14） |
| G2（1,200 筆訓練） | epoch 30/60 | epoch 30 | 0.00182（epoch 26） |
| G3（+ 距離特徵） | epoch 36/60 | epoch 35 | 0.00193（epoch 30） |

（參考：baseline GeoTransolver 最佳 val/MSE 0.0016、MGN 0.0078。訓練還沒跑完，先不下結論。）

暫停前也修了一個小問題：接續訓練時，「最佳 checkpoint」的紀錄會從 `best.json` 讀回來，不會被接續後的第一次驗證蓋掉。

**接續指令**（在 `deforming_plate_surrogate/` 下）：

```
python train.py --config-name=deforming_plate_mgn hydra.run.dir=./experiments/M1/outputs +model.processor_size=30 +model.hidden_dim_processor=256 +model.hidden_dim_node_encoder=256 +model.hidden_dim_edge_encoder=256 +model.hidden_dim_node_decoder=256
python train.py --config-name=deforming_plate_geotransolver hydra.run.dir=./experiments/G2/outputs "training.raw_data_dir=${hydra:runtime.cwd}/data_full/vtk/train1200" training.num_training_samples=1200
python train.py --config-name=deforming_plate_geotransolver hydra.run.dir=./experiments/G3/outputs "datapipe.static_features=[is_obstacle,is_handle,dist_handle,dist_obstacle]" model.functional_dim=7
```

**已經準備好、還沒開始的**：G4、G5（`model=geotransolver_one_shot_plate`，約束已驗證：固定端位移剛好 0、致動器軌跡跟 COMSOL 誤差 7×10⁻⁸ m）、G6（`data_full/vtk/train_mirror/`，2,000 筆）、G7。


**接續（2026-10-13）**：三個訓練用上面的指令重跑，確認 M1 從 epoch 16、G3 從 epoch 36 接著訓練（G2 載入 1,200 筆資料中）。console 輸出改成附加在各實驗資料夾的 `console.log`。

---

## G3 — 加「到固定端 / 到致動器的距離」特徵

**目的**：one-shot 模型要從 t0 網格猜整個變形，決定變形的是「離固定端多遠、離致動器多遠」。直接把這兩個距離當成每個節點的特徵給模型，看能不能降低泛化誤差。

**改了什麼**（其他跟 baseline 完全一樣：1,000 筆訓練、60 epoch）：
- `make_experiment_data.py --distances`：每個 VTP 加 `dist_handle`、`dist_obstacle`（t0 時每個節點到最近的固定端 / 致動器節點的距離，m）。1,400 個檔案約 4 分鐘；固定端 / 致動器節點本身距離為 0，最大 0.5 m。
- static features 從 `[is_obstacle, is_handle]` 變成 `[is_obstacle, is_handle, dist_handle, dist_obstacle]`，`functional_dim` 5 → 7。

```
python train.py --config-name=deforming_plate_geotransolver hydra.run.dir=./experiments/G3/outputs "datapipe.static_features=[is_obstacle,is_handle,dist_handle,dist_obstacle]" model.functional_dim=7
python post_processing/export_pred_vtu.py --run_dir experiments/G3/outputs --splits val,test --no_vtu --compare_dir experiments/G3
```

訓練：60 epoch（中途暫停一次，從 epoch 35 接續），最佳 val/MSE 0.00179 在 epoch 52（baseline 0.00160 在 epoch 38，但 val/MSE 跟相對 L2 誤差不完全一致，見 G1）。評估用 `checkpoints/best/`。

**結果**：

| | baseline val | **G3 val** | baseline test | G3 test |
|---|---|---|---|---|
| disp 平均 / 中位數 (%) | 23.85 / 18.24 | **22.47 / 16.86** | 21.77 / 14.63 | 20.40 / 14.40 |
| disp R² | 0.9420 | **0.9451** | 0.9417 | 0.9362 |
| stress 平均 / 中位數 (%) | 31.23 / 27.90 | **29.85 / 26.25** | 29.59 / 26.46 | 27.33 / 24.21 |
| stress R² | 0.6731 | **0.6864** | 0.8514 | 0.8724 |

**結論**：**小幅改善，保留**。val 上所有指標都變好（位移、應力誤差各降約 1.4 個百分點，R² 也上升），test 的誤差也下降，只有 test 位移 R² 略降（0.942 → 0.936）。改善幅度不大，而且每個設定只訓練一次（沒有重複不同 seed），有一部分可能是隨機波動，最後在 F1 合併時再確認。

---

## G2 — 訓練資料 1,000 → 1,200 筆

**目的**：`train.tfrecord` 其實有 1,200 筆（原始 README 寫 1,000），baseline 只用了前 1,000 筆。100 → 1,000 筆時誤差減半，再多 20% 還有沒有幫助？

**改了什麼**（其他跟 baseline 一樣）：
- `make_experiment_data.py --extra_train`：把 `train.tfrecord` 第 1000~1199 筆轉成 `data_full/vtk/train_extra/run1201~run1400.vtp`（約 40 秒），`data_full/vtk/train1200/` = train + train_extra 的 hard link（不佔額外空間）。
- `training.raw_data_dir` 指到 `train1200`、`num_training_samples=1200`。注意：epoch 數一樣是 60，所以總訓練步數多了 20%（72,000 vs 60,000 步）。

```
python train.py --config-name=deforming_plate_geotransolver hydra.run.dir=./experiments/G2/outputs "training.raw_data_dir=${hydra:runtime.cwd}/data_full/vtk/train1200" training.num_training_samples=1200
python post_processing/export_pred_vtu.py --run_dir experiments/G2/outputs --splits val,test --no_vtu --compare_dir experiments/G2
```

訓練：60 epoch（中途暫停一次，從 epoch 30 接續），最佳 val/MSE 0.00176 在 epoch 48。

**結果**：

| | baseline val | **G2 val** | baseline test | G2 test |
|---|---|---|---|---|
| disp 平均 / 中位數 (%) | 23.85 / 18.24 | **23.41 / 17.82** | 21.77 / 14.63 | 19.99 / 12.76 |
| disp R² | 0.9420 | **0.9459** | 0.9417 | 0.9406 |
| stress 平均 / 中位數 (%) | 31.23 / 27.90 | **30.70 / 26.84** | 29.59 / 26.46 | 28.00 / 25.25 |
| stress R² | 0.6731 | 0.6740 | 0.8514 | 0.8637 |

**結論**：**些微改善，保留**。val 各項都朝好的方向（位移 −0.4、應力 −0.5 個百分點），但幅度比 G3 小，在單次訓練的隨機波動範圍內；test 的誤差下降比較明顯（位移 21.8 → 20.0%）。多 20% 資料（加上多 20% 訓練步數）只帶來小幅進步，代表資料量已經不再是唯一瓶頸。因為「資料越多不會更差」，F1 會用 1,200 筆。

**G5 第一次啟動失敗（已修正）**：訓練用混合精度（AMP），模型輸出是 float16，硬約束把 float32 的座標寫進去時報 `Index put requires the source and destination dtypes match`。之前的單元測試是 float32 所以沒抓到。修正：`GeoTransolverOneShotPlate` 在套用硬約束前先把輸出轉成 float32；另外在 `torch.autocast(float16)` 下跑一次 forward + backward 確認沒問題後，G5 重新從頭訓練。

---

## G4 — 輸出用致動器行程尺度化

**目的**：變形大致跟致動器行程成正比。讓模型學「位移 ÷ 行程」（不同行程的 run 落在同一個尺度），希望改善大位移低估、小行程 run 相對誤差爆高。

**改了什麼**（其他跟 baseline 一樣）：新的模型類別 `rollout.GeoTransolverOneShotPlate`（`conf/model/geotransolver_one_shot_plate.yaml`），`stroke_scale=true`：模型輸出的殘差（位置跟應力）乘上 `|行程| / 5 cm`。網路架構、輸入、參數量都不變。

```
python train.py --config-name=deforming_plate_geotransolver hydra.run.dir=./experiments/G4/outputs model=geotransolver_one_shot_plate model.stroke_scale=true
python post_processing/export_pred_vtu.py --run_dir experiments/G4/outputs --splits val,test --no_vtu --compare_dir experiments/G4
```

（`export_pred_vtu.py` 原本只認得 `GeoTransolverOneShot` / `MeshGraphNetOneShot`，加上新類別的對應。）訓練 60 epoch，最佳 val/MSE 0.00161 在 epoch 38。

**結果**：

| | baseline val | G4 val | baseline test | G4 test |
|---|---|---|---|---|
| disp 平均 / 中位數 (%) | 23.85 / 18.24 | 23.37 / **16.11** | 21.77 / 14.63 | 23.06 / 16.14 |
| disp R² | 0.9420 | **0.9509** | 0.9417 | **0.9469** |
| stress 平均 / 中位數 (%) | 31.23 / 27.90 | 32.50 / 28.95 | 29.59 / 26.46 | 30.77 / 27.96 |
| stress R² | 0.6731 | 0.6594 | 0.8514 | 0.8376 |

**結論**：**好壞參半，不採用**。位移 R² 是目前所有實驗最高的（val 0.951、test 0.947），val 位移中位數也明顯下降——R² 由大位移主導，代表行程尺度化對大變形的 run 有幫助。但應力在 val、test 都變差，test 的位移平均誤差也上升。按「val 決定」的規則整體不算改善，不併入 F1。可以留作線索：如果只需要位移（或只對位置 channel 做尺度化、應力不乘），值得再試。

---

## G5 — 硬約束：固定端位移 = 0、致動器走已知軌跡

**目的**：固定端（clamped）位移本來就該是 0，致動器是剛體、軌跡已知（行程向量 × 時間曲線）。直接在輸出端強制這兩件事，讓模型容量集中在板上、輸出在物理上一致。

**改了什麼**（其他跟 baseline 一樣）：`GeoTransolverOneShotPlate`，`hard_bc=true`。
- 固定端節點：位置 = t0 座標（位移剛好 0）。
- 致動器節點：位置 = t0 座標 + 行程向量 × `actuator_profile[frame]`，應力 = 0。時間曲線從訓練資料量出來（`dataset_generation/actuator_profile.json`）：每一筆 run 都一樣（標準差 1e-6），致動器節點彼此的位移差最大 1.3 µm（剛體）。驗證：用真實 test 資料，固定端位移 0、致動器軌跡跟 COMSOL 誤差 7×10⁻⁸ m。
- 節點類型旗標在 datapipe 裡被 z-score 正規化過，模型內用 `feature_stats` 還原成 0/1。

```
python train.py --config-name=deforming_plate_geotransolver hydra.run.dir=./experiments/G5/outputs model=geotransolver_one_shot_plate model.hard_bc=true
python post_processing/export_pred_vtu.py --run_dir experiments/G5/outputs --ckpt experiments/G5/outputs/checkpoints/GeoTransolverOneShotPlate.0.60.mdlus --splits val,test --no_vtu --compare_dir experiments/G5/epoch_60
```

**結果**：

| | baseline val | G5 val（epoch 60） | baseline test | G5 test（epoch 60） |
|---|---|---|---|---|
| disp 平均 / 中位數 (%) | 23.85 / 18.24 | 24.21 / 17.76 | 21.77 / 14.63 | 22.45 / 14.51 |
| disp R² | 0.9420 | 0.9371 | 0.9417 | 0.9431 |
| stress 平均 / 中位數 (%) | 31.23 / 27.90 | 31.56 / 27.64 | 29.59 / 26.46 | 29.37 / 26.35 |
| stress R² | 0.6731 | 0.6667 | 0.8514 | 0.8545 |

**結論**：**精度沒有可量測的差別**（跟預期一致：baseline 在固定端的預測位移本來就只有約 0.5 mm，指標也只算板的節點）。但它保證固定端剛好不動、致動器剛好走對的軌跡，而且不花任何精度，所以**F1 會加上它**（為了物理一致性，不是為了精度）。

**另一個發現：用 val/MSE 選 checkpoint 不可靠**。`checkpoints/best/` 選到 epoch 26（val/MSE 0.00168），但那個 checkpoint 的位移誤差是 26.95%、應力 35.92%，比最後一個 epoch（24.21% / 31.56%）明顯差。val/MSE 是正規化後所有節點、所有 frame、位置跟應力 channel 混在一起算的，跟我們報告的「每筆 run 的相對 L2 誤差」不一致（G1 也看到類似現象）。之後比較時，同時看 best 跟最後一個 epoch，以 val 相對 L2 誤差為準。

---

## 一致的比較：全部用最後一個 epoch（60）

因為 G5 發現「用 val/MSE 選的最佳 checkpoint」不可靠，把 G2、G3、G4 也用 epoch 60 的 checkpoint 重算（`experiments/<id>/epoch_60/`），所有實驗用同一個準則比較：

```
python post_processing/export_pred_vtu.py --run_dir experiments/<id>/outputs --ckpt experiments/<id>/outputs/checkpoints/<Model>.0.60.mdlus --splits val,test --no_vtu --compare_dir experiments/<id>/epoch_60
```

| 實驗 | val disp 平均 / 中位數 | val disp R² | val stress 平均 | val stress R² | test disp 平均 / 中位數 | test stress 平均 |
|---|---|---|---|---|---|---|
| baseline | 23.85 / 18.24 | 0.9420 | 31.23 | 0.6731 | 21.77 / 14.63 | 29.59 |
| G2 1,200 筆 | 23.43 / 18.26 | **0.9457** | 30.52 | 0.6740 | **19.66 / 12.37** | 27.74 |
| G3 距離特徵 | **22.60** / 17.29 | 0.9440 | **29.36** | **0.6885** | 20.18 / 14.51 | **26.87** |
| G4 行程尺度化 | 22.67 / **15.76** | 0.9447 | 30.91 | 0.6713 | 20.97 / 12.87 | 29.23 |
| G5 硬約束 | 24.21 / 17.76 | 0.9371 | 31.56 | 0.6667 | 22.45 / 14.51 | 29.37 |

**修正 G4 的結論**：前面用 best checkpoint（epoch 38）得到「好壞參半」，但 epoch 60 的 G4 在 val、test 的位移跟應力都比 baseline 好（val 位移 23.85 → 22.67%、中位數 18.24 → 15.76%，應力 31.23 → 30.91%）。原本的「應力變差」是 epoch 38 那個 checkpoint 造成的。**G4 改判為小幅改善，F1 採用。**

G2、G3 的結論不變（epoch 60 跟 best checkpoint 的數字幾乎一樣）。

**之後的規則**：比較一律用最後一個 epoch；`checkpoints/best/` 仍會存，但不再當成預設。

`export_pred_vtu.py` 的預設 checkpoint 也改回「最後一個 epoch」（P2 時改成優先用 `best/`，現在撤回；要用 best 就明確傳 `--ckpt`）。

---

## M1 — MeshGraphNet 加大：message passing 15 → 30 步、hidden 128 → 256

**目的**：baseline MGN 欠擬合（train、test 都約 50%）。原因推測是 message passing 每步只傳一跳、感受範圍不夠，加上容量不足。兩個一起加大，看能不能脫離欠擬合。

**改了什麼**（其他跟 baseline MGN 一樣：1,000 筆、60 epoch）：`processor_size` 15 → 30，`hidden_dim_processor / node_encoder / edge_encoder / node_decoder` 128 → 256。參數量 2.36 M → **18.2 M**（7.7 倍）。

```
python train.py --config-name=deforming_plate_mgn hydra.run.dir=./experiments/M1/outputs +model.processor_size=30 +model.hidden_dim_processor=256 +model.hidden_dim_node_encoder=256 +model.hidden_dim_edge_encoder=256 +model.hidden_dim_node_decoder=256
python post_processing/export_pred_vtu.py --run_dir experiments/M1/outputs --splits train,val,test --no_vtu --compare_dir experiments/M1
```

訓練：60 epoch（中途暫停一次，從 epoch 15 接續），每 epoch 中位數 351 s（跟其他實驗共用 GPU；baseline MGN 152 s），總共約 6 小時。最後 train loss 0.0080（baseline 0.0111）。

**結果**（epoch 60）：

| | baseline MGN | M1 |
|---|---|---|
| train disp 平均 (%) | 50.18 | **44.60** |
| val disp 平均 / 中位數 (%) | **49.74 / 43.10** | 50.60 / 45.04 |
| val disp R² | **0.7295** | 0.6772 |
| val stress 平均 (%) / R² | **50.65 / 0.4636** | 51.26 / 0.4596 |
| test disp 平均 / 中位數 (%) | **50.45 / 41.20** | 52.07 / 41.82 |
| test disp R² | **0.6660** | 0.6242 |
| test stress 平均 (%) / R² | 50.67 / 0.5546 | **49.99 / 0.5729** |

**結論**：**沒有改善**。參數多 7.7 倍、message passing 多一倍，train 誤差只從 50% 降到 45%，val / test 沒有變好（甚至略差），每個 epoch 慢一倍多。MGN 的瓶頸不是容量：30 步 message passing 在約 1,000 節點的四面體網格上仍然偏局部，one-shot 需要的「致動器推在哪 → 整塊板怎麼彎」是全域關係。要讓 MGN 有競爭力，需要架構上的改變（多尺度 / 粗網格、全域節點，或改成逐步的自迴歸預測），單純加大不值得。MGN 部分到此為止，最終比較用 baseline MGN。

---

## G6 — 資料增強：y 方向鏡射

**目的**：材料是等向性的，把整個樣本鏡射後物理上仍成立，等於免費多一倍資料。

**改了什麼**：`make_experiment_data.py --mirror` 建 `data_full/vtk/train_mirror/`：1,000 筆原始（hard link）+ 1,000 筆鏡射（y → −y：座標、位移的 y 分量、致動器行程 y 分量一起翻；應力不變）。檢查過：座標 y 剛好相反、x 相同、位移 y 相反、應力相同。訓練 2,000 筆、**30 epoch**（每 epoch 2,000 步，總步數 60,000 跟 baseline 相同，避免「只是訓練比較久」的混淆）。

```
python train.py --config-name=deforming_plate_geotransolver hydra.run.dir=./experiments/G6/outputs "training.raw_data_dir=${hydra:runtime.cwd}/data_full/vtk/train_mirror" training.num_training_samples=2000 training.epochs=30 training.validation_freq=1
python post_processing/export_pred_vtu.py --run_dir experiments/G6/outputs --splits val,test --no_vtu --compare_dir experiments/G6
```

**結果**（最後一個 epoch，30）：

| | baseline val | G6 val | baseline test | G6 test |
|---|---|---|---|---|
| disp 平均 / 中位數 (%) | **23.85 / 18.24** | 26.38 / 21.47 | **21.77 / 14.63** | 26.22 / 18.94 |
| disp R² | **0.9420** | 0.9378 | **0.9417** | 0.9211 |
| stress 平均 / 中位數 (%) | **31.23 / 27.90** | 34.97 / 30.48 | **29.59 / 26.46** | 32.03 / 28.92 |
| stress R² | **0.6731** | 0.6251 | **0.8514** | 0.8145 |

**結論**：**變差，不採用**。原因在鏡射的方式：所有真實的板都在 y = 0~0.5 m，對 y = 0 鏡射後的副本落在 y = −0.5~0，**這個區域 val / test 從來不會出現**。模型的輸入是絕對座標，所以一半的訓練花在用不到的區域；在總步數相同下，等於真實分佈只訓練了一半。正規化統計量也被拉偏：

| | pos_mean y | pos_std y |
|---|---|---|
| baseline | 0.25 | 0.139 |
| G6 | 0.00 | 0.286（變兩倍） |

y 方向的標準差變兩倍，等於真實板在 y 方向的解析度減半。**教訓**：對絕對座標的模型做幾何增強，增強後的樣本要留在測試資料的分佈裡。可以重試的做法：對板自己的中線鏡射（y → y_max − y），副本會留在 y = 0~0.5。這次不重做，不併入 F1。

---

## G7 — 正則化：dropout 0.1 + weight decay 1e-4 → 1e-2

**目的**：GeoTransolver 7.2 M 參數學 1,000 筆，train 12% / test 22% 有泛化落差，試試正則化。

**改了什麼**（其他跟 baseline 一樣）：GeoTransolver `dropout=0.1`（原本 0），`training.optimizer_weight_decay` 1e-4 → 1e-2（Muon 跟 AdamW 兩部分都會用到，見 `utils.build_muon_optimizer`）。

```
python train.py --config-name=deforming_plate_geotransolver hydra.run.dir=./experiments/G7/outputs +model.dropout=0.1 training.optimizer_weight_decay=0.01
python post_processing/export_pred_vtu.py --run_dir experiments/G7/outputs --splits val,test --no_vtu --compare_dir experiments/G7
```

訓練 60 epoch，最後 train loss 0.00081（baseline 0.00074，略高——正則化讓訓練擬合變鬆一點，符合預期）。

**結果**（epoch 60）：

| | baseline val | G7 val | baseline test | G7 test |
|---|---|---|---|---|
| disp 平均 / 中位數 (%) | 23.85 / 18.24 | **23.45 / 17.61** | 21.77 / 14.63 | 21.27 / 14.80 |
| disp R² | 0.9420 | **0.9423** | **0.9417** | 0.9335 |
| stress 平均 / 中位數 (%) | 31.23 / 27.90 | **30.41 / 27.44** | 29.59 / 26.46 | **28.48 / 25.41** |
| stress R² | 0.6731 | **0.6766** | 0.8514 | **0.8560** |

**結論**：**些微改善**（val 位移 −0.4、應力 −0.8 個百分點），幅度跟 G2 差不多，在單次訓練的隨機波動範圍內；test 位移 R² 略降。資料到 1,000 筆以上後過擬合已經不嚴重，正則化不是主要的槓桿。照「val 有改善就採用」的規則，另外訓練 **F1b = F1 + G7**：F1 跟 F1b 的差別就是 G7 在組合裡的效果。

---

## F1 — 合併：G2 + G3 + G4 + G5

**改了什麼**：1,200 筆訓練（G2）+ 距離特徵（G3）+ 行程尺度化（G4）+ 硬約束（G5），其他跟 baseline 一樣（60 epoch）。G7 另外在 F1b 測。

```
python train.py --config-name=deforming_plate_geotransolver hydra.run.dir=./experiments/F1/outputs "training.raw_data_dir=${hydra:runtime.cwd}/data_full/vtk/train1200" training.num_training_samples=1200 "datapipe.static_features=[is_obstacle,is_handle,dist_handle,dist_obstacle]" model=geotransolver_one_shot_plate model.functional_dim=7 model.stroke_scale=true model.hard_bc=true
python post_processing/export_pred_vtu.py --run_dir experiments/F1/outputs --splits val,test --no_vtu --compare_dir experiments/F1
```

訓練 60 epoch，每 epoch 約 100 s（跟其他實驗共用 GPU），最後 train loss 0.00058（baseline 0.00074）。

**結果**（epoch 60）：

| | baseline val | **F1 val** | baseline test | **F1 test** |
|---|---|---|---|---|
| disp 平均 / 中位數 (%) | 23.85 / 18.24 | **20.94 / 15.17** | 21.77 / 14.63 | **19.67 / 11.15** |
| disp R² | 0.9420 | **0.9505** | **0.9417** | 0.9220 |
| stress 平均 / 中位數 (%) | 31.23 / 27.90 | **29.01 / 24.51** | 29.59 / 26.46 | **26.19 / 22.81** |
| stress R² | 0.6731 | **0.6866** | 0.8514 | **0.8799** |

**結論**：**到目前最好的組合**：val 位移誤差 −2.9、中位數 −3.1 個百分點，應力 −2.2，val 的 R² 也都上升；test 的誤差同樣下降（位移中位數 14.6 → 11.2%）。各項單獨的改善（各約 0.4~1.4 個百分點）加起來大致疊加。

**要注意的地方**：test 位移 R² 反而下降（0.942 → 0.922）。逐筆看：F1 在 100 筆 test 裡 60 筆比較好；R² 由變形最大的幾筆主導，其中最大的 `run1195`（最大位移 596 mm）誤差 32 → 45%、`run1106`（300 mm）6.9 → 17.6%。退步最多的另一類是行程很小的 run（1.3~1.4 cm，例如 `run1152`、`run1159`），推測跟 G4 的行程尺度化有關（小行程時網路輸出被乘上約 0.27）。之後可以試「只對位置做尺度化、並設一個下限」。

---

## F1b — F1 + G7（正則化）→ 最終模型

**改了什麼**：F1 再加 G7（dropout 0.1、weight decay 1e-2）。

```
python train.py --config-name=deforming_plate_geotransolver hydra.run.dir=./experiments/F1b/outputs "training.raw_data_dir=${hydra:runtime.cwd}/data_full/vtk/train1200" training.num_training_samples=1200 "datapipe.static_features=[is_obstacle,is_handle,dist_handle,dist_obstacle]" model=geotransolver_one_shot_plate model.functional_dim=7 model.stroke_scale=true model.hard_bc=true +model.dropout=0.1 training.optimizer_weight_decay=0.01
```

**結果**（epoch 60）：

| | baseline val | F1 val | **F1b val** | baseline test | F1 test | **F1b test** |
|---|---|---|---|---|---|---|
| disp 平均 / 中位數 (%) | 23.85 / 18.24 | 20.94 / **15.17** | **20.39** / 15.50 | 21.77 / 14.63 | 19.67 / 11.15 | **18.44 / 11.02** |
| disp R² | 0.9420 | 0.9505 | **0.9551** | **0.9417** | 0.9220 | 0.9345 |
| stress 平均 / 中位數 (%) | 31.23 / 27.90 | 29.01 / 24.51 | **27.99 / 23.82** | 29.59 / 26.46 | 26.19 / 22.81 | **25.51 / 22.69** |
| stress R² | 0.6731 | 0.6866 | **0.6888** | 0.8514 | 0.8799 | **0.8854** |

**結論**：G7 在組合裡也有幫助：除了 val 位移中位數略升（15.17 → 15.50%），其他指標都比 F1 好，test 位移 R² 的下降也大致收回（0.922 → 0.935）。**選 F1b 當最終模型。**

跟 baseline 比（同樣 60 epoch、同樣架構跟參數量）：val 位移誤差 23.85 → **20.39%**（−3.5 個百分點，相對降低 15%），應力 31.23 → **27.99%**；test 位移 21.77 → **18.44%**、中位數 14.63 → **11.02%**，應力 29.59 → **25.51%**。test 位移 R² 仍略低於 baseline（0.942 → 0.935），原因同 F1：最大變形的幾筆（例如 `run1195`）還是被低估。

---

## 總結（GeoTransolver 實驗，最後一個 epoch）

`post_processing/plot_experiments.py` 產生（實心 = val，用來選；斜線 = test，只報告；虛線 = baseline 的 val）：

![Displacement error per experiment](experiments_disp.png)

![von Mises stress error per experiment](experiments_stress.png)

| 實驗 | 改了什麼 | val 位移 | val 應力 | 判定 |
|---|---|---|---|---|
| baseline | 1,000 筆、60 epoch | 23.85 | 31.23 | — |
| G1 | 用 val/MSE 最佳的 checkpoint | 23.62 | 31.74 | 無實質改善 |
| G2 | 1,200 筆訓練 | 23.43 | 30.52 | 些微改善 ✔ |
| G3 | 距離特徵 | **22.60** | **29.36** | 小幅改善 ✔ |
| G4 | 行程尺度化 | 22.67 | 30.91 | 小幅改善 ✔ |
| G5 | 硬約束 | 24.21 | 31.56 | 精度不變，物理一致 ✔ |
| G6 | y 鏡射增強 | 26.38 | 34.97 | 變差 ✘ |
| G7 | dropout + weight decay | 23.45 | 30.41 | 些微改善 ✔ |
| F1 | G2+G3+G4+G5 | 20.94 | 29.01 | |
| **F1b（最終）** | **F1 + G7** | **20.39** | **27.99** | **選用** |
| M1（MGN） | 30 步、hidden 256 | 50.60（baseline MGN 49.74） | 51.26 | 無改善 ✘ |

**學到的**：
1. 單一改動各自只帶來 0.4~1.4 個百分點，但**合在一起大致可疊加**，F1b 比 baseline 降 3.5 個百分點（相對 15%）。
2. **用 val/MSE 自動選 checkpoint 不可靠**（G1、G5）：它是正規化後位置跟應力混在一起的 MSE，跟每筆 run 的相對誤差不一致；一律用最後一個 epoch 比較。
3. **幾何增強要留在測試資料的分佈裡**（G6）：對絕對座標的模型，對 y=0 鏡射會把資料搬到測試時不會出現的區域。
4. **MGN 的瓶頸在架構**（M1）：參數多 7.7 倍也沒用，局部的 message passing 不適合 one-shot 的全域預測。
5. 每個設定只訓練一次，沒有重複不同 seed；0.5 個百分點左右的差異可能在隨機波動範圍內。

---

## F2 — 最終模型的完整輸出

```
python post_processing/export_pred_vtu.py --run_dir experiments/F1b/outputs --tag geotransolver_final
python post_processing/plot_r2_scatter.py --model geotransolver_final
python post_processing/make_compare_gif.py --model geotransolver_final --run run<1101..1120>
python post_processing/plot_error_bars.py
python post_processing/plot_experiments.py
```

- `export_pred_vtu.py` 加了 `--tag`，讓最終模型的輸出不會蓋掉 baseline：`data_full/compare_vtu/predict_geotransolver_final/`（train 1,000 + val 100 + test 100 筆完整 VTU）、`metrics_geotransolver_final.csv`、`summary_geotransolver_final.json`。
- 最終模型各 split：train 位移 8.83%（R² 0.997）、val 20.39%（0.955）、test 18.44%（0.935）；應力 train 23.2%、val 28.0%、test 25.5%。
- R² 散佈圖 `r2_scatter_geotransolver_final.png`（test：位移 0.9345、應力 0.8854）；前 20 筆 test 的動圖 `figures/gifs/run11xx_geotransolver_final_true_pred_error.gif`；柱狀圖加上最終模型（綠色）；各實驗比較圖 `experiments/experiments_{disp,stress}.png`。
- 同樣 20 筆 test（兩次實驗共同的）位移平均誤差：100 筆訓練 45.1% → baseline 22.6% → **最終 18.6%**。

**F3**：重現指南新增 Part 6（實驗表、比較圖、最終模型、學到的），README 更新目前結果；notebook 新增 Part 5（從各實驗的 `summary_*.json` 讀表格、顯示比較圖、最終模型對 baseline、R² 圖、動圖）。notebook 用 nbconvert 重新執行完畢（42 個 cell、0 個錯誤），存為 `demo/deforming_plate_tutorial.ipynb`。

**清單全部完成（2026-10-13）。**
