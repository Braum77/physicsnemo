# Deforming Plate 代理模型：GeoTransolver vs. MeshGraphNet 重現指南

本文件記錄如何用 DeepMind 的 **deforming_plate** 資料集（COMSOL 模擬：剛性致動器推壓超彈性板，四面體網格，每筆 400 個時間步），套用跟 `bumper beam` 範例**同一條 pipeline、同一套資料夾結構**，訓練兩個 one-shot 代理模型並比較：

- **GeoTransolver**（`rollout.GeoTransolverOneShot`）：節點上的 attention + 一個共用、壓縮過的 context
- **MeshGraphNet**（`rollout.MeshGraphNetOneShot`）：沿網格邊做 message passing

兩個模型吃**完全一樣**的資料、輸入、輸出，所以 VTU、`metrics_*.csv`、R² 散佈圖、True / Pred / Error 動圖都可以一對一比較。

原本的 `examples/structural_mechanics/deforming_plate/`（DeepMind 風格的自迴歸 HybridMeshGraphNet，README 寫在 8×H100 上訓練 20 小時）完全沒有動；本範例是獨立的新資料夾 `deforming_plate_surrogate/`。

教學 notebook：[`demo/deforming_plate_tutorial.ipynb`](demo/deforming_plate_tutorial.ipynb)（跟本文件同樣順序，所有數字、圖、動圖都是真實資料跑出來的）。

## 整體流程圖

```
DeepMind tfrecords（meta.json + train/valid/test，只下載前面一段）
   -> dataset_generation/convert_to_vtp.py   -> data_full/vtk/{train,val,test}/runN.vtp（每筆 51 個 frame）
   -> vtp_reader.Reader + datapipe            -> SimSample（座標 + 節點類型旗標、致動器行程、目標）
   -> train.py（GeoTransolver | MeshGraphNet）-> outputs_geotransolver/、outputs_mgn/
   -> post_processing/export_vtu.py           -> data_full/compare_vtu/comsol/（真值 VTU）
   -> post_processing/export_pred_vtu.py      -> data_full/compare_vtu/predict_<model>/ + metrics_<model>.csv
   -> plot_r2_scatter.py、make_compare_gif.py -> R² 散佈圖、Ground Truth | Prediction | Error 動圖
```

本文用完整資料集裡的 **1,000 筆訓練**（`train.tfrecord` 共 1,200 筆，取前 1,000 筆）、**100 筆驗證、100 筆測試**（valid / test 全部），每個模型 60 epoch（60,000 個訓練步），一張 8 GB GPU。第一次先用小規模（100 / 5 / 20 筆、300 epoch）跑過一次，結果保留在 `archive_small_100/`，Part 5 有兩者的比較。Part 6 是之後一次一個改動的改善實驗，最終模型把 test 位移誤差從 21.8% 降到 **18.4%**。

---

## Part 1 — 環境

沿用 bumper beam 的 Windows `.venv`（PhysicsNeMo editable install、CUDA 版 PyTorch），另外裝：

```powershell
cd examples\structural_mechanics\deforming_plate_surrogate
..\..\..\.venv\Scripts\python.exe -m pip install tfrecord torch_geometric
..\..\..\.venv\Scripts\python.exe -m pip install -e third_party\torch_scatter_shim
```

| 套件 | 用途 | 備註 |
|---|---|---|
| `tfrecord` | 不裝 TensorFlow 也能讀 DeepMind 的 tfrecord | 純 Python |
| `torch_geometric` | MeshGraphNet 的圖結構 | 純 Python |
| `torch_scatter` | MeshGraphNet 把邊訊息聚合到節點 | 見下方踩坑 |

> **踩坑 1 — `torch_scatter` 沒有可用的 wheel**：PyTorch 2.14 + CUDA 13.0 沒有對應的 `torch_scatter` 預編譯檔，從原始碼編又需要 nvcc + MSVC（這台機器都沒有）。PhysicsNeMo 其實只用到 `torch_scatter.scatter`（MeshGraphNet）跟 `segment_csr`（FIGConvUNet 在 import 時會拿），所以 `third_party/torch_scatter_shim/` 用 PyTorch 原生的 `Tensor.scatter_reduce_` 實作這兩個函式，打包成一個叫 `torch_scatter` 的小套件裝進 venv。PhysicsNeMo 是用「套件有沒有安裝 + 版本」判斷 PyG 能不能用，所以它必須是真的安裝的套件（有 metadata），不能只放在 `sys.path`。移除：`pip uninstall torch_scatter`。

> **踩坑 2 — Windows 沒有 Triton**：MeshGraphNet 的 message passing 函式（`gnn_layers.utils.sum_edge_node_feat`）加了 `@torch.compile`，預設的 Inductor backend 需要 Triton，Windows 上沒有，訓練一跑就報錯。`rollout.py` 在偵測不到 Triton 時把 TorchDynamo 關掉（`torch._dynamo.config.disable = True`），這些函式改成一般 eager 執行，結果一樣。GeoTransolver 不受影響。

---

## Part 2 — 資料集：DeepMind deforming_plate

每一筆是一塊超彈性板（四面體網格，約 800~1,300 個節點），被一個剛性**致動器**推進去再放開。節點有三種類型：

| `node_type` | 意義 | 在模型裡 |
|---|---|---|
| 0 | 板（自由） | 要預測 |
| 1 | 致動器（obstacle），運動是給定的 | 旗標 `is_obstacle`；它怎麼動由全域輸入決定 |
| 3 | handle，固定端 | 旗標 `is_handle` |

### 2.1 下載

完整資料集 11.5 GB（train 1,200 / valid 100 / test 100 筆；原始 README 寫 train 1,000 筆，實際數過是 1,200），本文機器約 6 MB/s、25 分鐘：

```bash
cd dataset_generation/raw
U=https://storage.googleapis.com/dm-meshgraphnets/deforming_plate
curl -o meta.json $U/meta.json
curl -o train.tfrecord $U/train.tfrecord     # 9.9 GB，1,200 筆
curl -o valid.tfrecord $U/valid.tfrecord     # 0.8 GB，100 筆
curl -o test.tfrecord  $U/test.tfrecord      # 0.8 GB，100 筆
```

只想快速試跑的話：tfrecord 是一筆接一筆寫的，用 HTTP range request 只抓檔案開頭就能拿到前面幾筆（例如 `curl -r 0-1300000000 -o train_part.tfrecord $U/train.tfrecord` 約 157 筆），`tfrecord_io.iter_records` 遇到最後一筆被截斷時會乾淨地停下來。`convert_to_vtp.py` 有 `<split>.tfrecord` 就用完整檔，沒有就用 `<split>_part.tfrecord`。

### 2.2 致動器怎麼動

實際看資料發現：致動器沿**一條直線等速**移動（**依 run 不同，沿 x 或沿 z**；完整的 1,200 筆裡 x 584 筆、z 616 筆），在 **step 360** 折返，step 399 退回原位。所以每筆的全域輸入是「致動器在折返點的位移向量」：

`actuator_stroke_x_cm / actuator_stroke_y_cm / actuator_stroke_z_cm`（`global_features.json`，行程長度 1~10 cm）

> **踩坑 3 — 不要只用一個軸**：一開始只取 z 方向位移當全域參數，結果一半的 run 行程變成 0（它們其實是沿 x 推）。換成完整的 3 分量向量後，1,200 筆的折返點全部一致在 step 360，行程長度 1.0~10.0 cm。

### 2.3 轉成 VTP（跟 bumper beam pipeline 同格式）

```bash
cd dataset_generation
python convert_to_vtp.py          # 1000 / 100 / 100 筆（train 取前 1,000 筆），約 2 分鐘
```

- 每筆存一個 `data_full/vtk/{train,val,test}/runN.vtp`（train run1~1000、val run1001~1100、test run1101~1200），對照表在 `runs.json`；1.7 GB。
- 400 步裡取 **51 個 frame**（`np.linspace(0, 399, 51)`），跟 bumper beam 一樣。資料集沒有物理時間步長，時間標籤用 `step / 1000`（`t0.000 ... t0.399`）。
- **faces 存每個四面體的 4 個三角形**，這樣 reader 建出來的圖邊就是所有四面體邊；真正的四面體連接關係另外存在 field data `tetra`，匯出 VTU 時用。
- point data：`displacement_t*`（m）、`stress_vm_t*`（**MPa**）、`node_type`、`is_obstacle`、`is_handle`。

> **為什麼應力要換成 MPa**：原始資料是 Pa（最大約 4×10⁵）。訓練的 loss 是所有輸出 channel 一起算的單一 MSE，而且 datapipe 只對位置做正規化。bumper beam 的 Part 6.4 已經看到尺度不對的額外 channel 會把位移精度拖垮，所以這裡先把應力換成 MPa（0.01~1 的量級），跟正規化後的位置差不多大。

### 2.4 真值轉 VTU（ParaView 用）

```powershell
..\..\..\.venv\Scripts\python.exe post_processing\export_vtu.py     # 1,200 筆，約 2 分鐘，4.8 GB
```

```
data_full/compare_vtu/comsol/<split>/runN/runN.pvd              <- ParaView 開這個
data_full/compare_vtu/comsol/<split>/runN/vtu/runN_000.vtu ... runN_050.vtu
```

用真正的四面體 cell，point data：`displacement`（m）、`stress_vm`（MPa）、`node_type`。

---

## Part 3 — 兩個模型與訓練

兩個都是 **one-shot**：一次 forward 從 t0 的網格預測全部 50 個未來 frame。輸入輸出完全一樣：

| | 形狀 | 說明 |
|---|---|---|
| 節點座標（t0） | `[N, 3]` | N ≈ 800~1,300 |
| 節點類型旗標 | `[N, 2]` | `is_obstacle`、`is_handle`（static features） |
| 致動器行程 | `[1, 3]` | 全域輸入，cm |
| **輸出** | `[N, 50, 4]` | 50 個 frame × (位置 3 + von Mises 應力 1) |

輸入怎麼進模型：

| | GeoTransolver | MeshGraphNet |
|---|---|---|
| 節點特徵 | 座標 + 旗標 → encoder（`functional_dim = 5`） | 座標 + 旗標 + 致動器行程複製到每個節點（`input_dim_nodes = 8`） |
| 致動器行程 | global tokenizer → 共用 context `C_x` | 每個節點特徵的一部分 |
| 幾何 | geometry tokenizer + ball-query 局部特徵 → `C_x` 與每節點特徵 | 網格邊本身（每條邊 `dx, dy, dz, |d|`） |
| 交互作用 | slice self-attention + 對 `C_x` 的 cross-attention，6 層 | 沿四面體邊 15 次 message passing |
| 感受範圍 | 一層就是全域 | 局部：每一步只往外一跳 |

設定檔：`conf/deforming_plate_geotransolver.yaml`、`conf/deforming_plate_mgn.yaml`（資料路徑用 `${hydra:runtime.cwd}` 從啟動資料夾組出絕對路徑，命令列不用再傳路徑）。

```powershell
cd examples\structural_mechanics\deforming_plate_surrogate
..\..\..\.venv\Scripts\python.exe train.py --config-name=deforming_plate_geotransolver   # -> outputs_geotransolver/
..\..\..\.venv\Scripts\python.exe train.py --config-name=deforming_plate_mgn             # -> outputs_mgn/
```

兩個設定：1,000 筆訓練、100 筆驗證、60 epoch（每個 epoch 1,000 步，共 60,000 步）、Muon optimizer、每 2 epoch 驗證一次、每 5 epoch 存一次 checkpoint。本文兩個模型是在同一張 GPU 上同時訓練的。

實測（兩個模型同時跑在一張 RTX 4060 Ti 8 GB）：

| | GeoTransolver | MeshGraphNet |
|---|---|---|
| 參數量 | 7,173,646 | 2,358,216 |
| 每 epoch（1,000 步，中位數） | 90 s | 152 s |
| 60 epoch 總時間 | 1.5 h | 2.9 h |
| 最後的 train loss | 0.00074 | 0.0111 |
| 最後 / 最佳 val/MSE（100 筆驗證） | 0.0019 / 0.0016（epoch 38） | 0.0087 / 0.0078（epoch 22） |

跟第一次小規模實驗（100 筆訓練，最佳 val/MSE 0.0149 / 0.0210）比，**驗證誤差降到約 1/10（GeoTransolver）跟 1/3（MeshGraphNet）**，而且之後沒有再明顯回升——過擬合基本消失。

TensorBoard（兩個模型一起看）：

```powershell
..\..\..\.venv\Scripts\python.exe -m tensorboard.main --logdir_spec geotransolver:outputs_geotransolver\tensorboard_logs,mgn:outputs_mgn\tensorboard_logs
```

每次驗證 `train.py` 也會把第一個驗證 run 最後一個 frame 的 Ground Truth / Prediction / Error 三欄圖寫進 **Images** 分頁。（本文這兩次訓練記錄的圖片標題還是 bumper beam renderer 的「CAE/OpenRadioss」，MeshGraphNet 的圖也寫成「GeoTransolver」；之後的訓練已修正成 COMSOL 跟實際的模型名稱。notebook 裡改用最終 checkpoint 重新畫同一張圖。）

---

## Part 4 — 預測、VTU 匯出與比較

### 4.1 兩個模型都匯出 VTU

```powershell
..\..\..\.venv\Scripts\python.exe post_processing\export_pred_vtu.py --run_dir outputs_geotransolver
..\..\..\.venv\Scripts\python.exe post_processing\export_pred_vtu.py --run_dir outputs_mgn
```

腳本從訓練資料夾讀 `.hydra/config.yaml`（特徵、frame 數）、`stats/`（正規化統計量）、`checkpoints/`（最新的 `.mdlus`），模型類別直接從 `.mdlus` 的 `args.json` 判斷，所以同一支腳本兩個模型都能用：

```
data_full/compare_vtu/
  comsol/<split>/runN/                  真值
  predict_geotransolver/<split>/runN/   runN.pvd + vtu/（跟 comsol 同樣的 frame）
  predict_mgn/<split>/runN/
  metrics_geotransolver.csv、metrics_mgn.csv
```

預測 VTU 的 point data：`displacement`、`error_displacement`（m）、`stress_vm`、`error_stress_vm`（MPa）、`node_type`。

**誤差定義**：相對 L2 誤差（%）`100 × ‖pred − true‖ / ‖true‖`，只算**板的節點**（`node_type ≠ 1`），一個 run 的全部 50 個預測 frame 一起算。致動器的運動是輸入，所以不算進去。`run = mean` 的列是各 split 跟全部 run 的平均。

平均相對 L2 誤差（%），板的節點：

| split | GeoTransolver disp | GeoTransolver stress | MeshGraphNet disp | MeshGraphNet stress |
|---|---|---|---|---|
| train（1,000） | **12.2** | **26.9** | 50.2 | 50.6 |
| val（100） | **23.8** | **31.2** | 49.7 | 50.7 |
| test（100） | **21.8** | **29.6** | 50.5 | 50.7 |
| test 中位數 | **14.6** | **26.5** | 41.2 | 44.1 |

柱狀圖（`post_processing/plot_error_bars.py`，每個物理量一張）：兩個模型各有 1,000 筆訓練（實心）跟 100 筆訓練（`archive_small_100/`，淺色斜線）兩個版本；長條 = 平均、圓點 = 中位數。兩次實驗的 train / val / test 筆數不同，所以最右邊（灰底）另外比較兩次實驗**共同的 20 筆 test**，那一組才是嚴格公平的比較。`ux/uy/uz` 沒放進來，原因見下方。

![Displacement error per split](figures/error_bars_disp.png)

![von Mises stress error per split](figures/error_bars_stress.png)

- **GeoTransolver 在 100 筆 test 裡有 90 筆位移誤差比 MeshGraphNet 小。**
- **GeoTransolver**：train 12% / test 22%，差距比小規模實驗（3.5% / 45%）小很多，泛化正常；train 誤差本身還有下降空間，代表再多訓練幾個 epoch 還會進步（驗證誤差在 epoch 60 還在緩降）。
- **MeshGraphNet**：train 跟 test 都在 50% 左右——它**連訓練資料都擬合不好**（欠擬合），問題不在資料量，而在模型本身（見 Part 5）。
- 平均值被少數 run 拉高：GeoTransolver 最差的三筆是 run1107（146%）、run1200（101%）、run1168（71%），都是相對誤差分母（真實位移）很小或變形特別大的 run；中位數比較有代表性。
- `ux / uy / uz` 的百分比很大，是因為推的方向以外的分量真值很小；判斷精度看 `disp` 跟 `stress_vm`。

### 4.2 R² 散佈圖（test，逐節點）

```powershell
..\..\..\.venv\Scripts\python.exe post_processing\plot_r2_scatter.py --model geotransolver
..\..\..\.venv\Scripts\python.exe post_processing\plot_r2_scatter.py --model mgn
```

| R²（test，100 筆 × 50 frame × 板的全部節點，417 萬點） | 位移 \|u\| | von Mises 應力 |
|---|---|---|
| GeoTransolver | **0.942** | **0.851** |
| MeshGraphNet | 0.666 | 0.555 |

**GeoTransolver**：

![R² scatter, GeoTransolver, test set](figures/r2_scatter_test_geotransolver.png)

**MeshGraphNet**：

![R² scatter, MeshGraphNet, test set](figures/r2_scatter_test_mgn.png)

GeoTransolver 的點集中在對角線上；最大位移（400 mm 以上）那一段整體低估，是剩下誤差的主要來源。MeshGraphNet 的點散得很開，應力尤其明顯。

### 4.3 Ground Truth | Prediction | Error 動圖

```powershell
..\..\..\.venv\Scripts\python.exe post_processing\make_compare_gif.py --model geotransolver --run <run>
..\..\..\.venv\Scripts\python.exe post_processing\make_compare_gif.py --model mgn --run <run>
```

直接讀兩組 VTU 時間序列（COMSOL 跟預測），只畫四面體網格的外表面。兩列：位移大小（mm）、von Mises 應力（MPa）；誤差欄畫在真值的變形形狀上，色階獨立。

**視角（所有 run 共用同一個）**：z 朝上，仰角 30°、方位角 −45°（matplotlib 慣例，相機在 +x / −y 的對角方向）。固定端（clamped 節點）幾乎每一筆都在 y_min 那一端，所以這個視角讓**固定面在左前方**、自由端往右後方。座標照原樣畫，不做每個 run 各自的旋轉，所以往 +z 推的 run 看起來致動器是往上推。`--elevation` / `--azimuth` 可以改視角；`--flip_up_runs` 會把往 +z 推的 run 繞 x 軸轉 180°，讓它們也畫成往下壓（那些 run 的 z 會朝下）。

下面這一筆 `run1110`（致動器沿 +x 推 3.6 cm），是前 20 筆 test 裡 GeoTransolver 位移誤差在中位數的那一筆；它跟小規模實驗的 `run115` 是**同一個模擬**（`test.tfrecord` 第 9 筆），兩個模型用同一個視角：

**GeoTransolver**（位移誤差 11.3%、應力誤差 28.5%；小規模實驗同一筆是 34.2% / 35.0%）：

![run1110 true / pred / error, GeoTransolver](figures/run1110_geotransolver_true_pred_error.gif)

**MeshGraphNet**（位移誤差 30.5%、應力誤差 44.9%；小規模實驗同一筆是 45.2% / 48.9%）：

![run1110 true / pred / error, MeshGraphNet](figures/run1110_mgn_true_pred_error.gif)

前 20 筆 test（run1101~run1120）兩個模型的動圖都在 `figures/gifs/runN_<model>_true_pred_error.gif`（共 40 個）。全部 100 筆都要的話：`make_compare_gif.py --model <tag> --all`（每個約 8 MB）。

---

## Part 5 — 結論

### 5.1 1,000 筆 vs. 100 筆訓練資料（同樣 20 筆 test）

小規模實驗的 20 筆 test 就是 `test.tfrecord` 的前 20 筆，也就是完整資料集的 run1101~run1120（`runs.json` 用同一個 record 對應），所以可以在**完全相同的 20 筆**上比較：

| 位移誤差（%） | 100 筆訓練：平均 / 中位數 | 1,000 筆訓練：平均 / 中位數 | 應力誤差平均：100 → 1,000 筆 |
|---|---|---|---|
| GeoTransolver | 45.1 / 31.6 | **22.6 / 11.2** | 42.3 → **29.5** |
| MeshGraphNet | 96.4 / 54.1 | **59.8 / 36.1** | 72.3 → **55.9** |

**資料多 10 倍，GeoTransolver 的位移誤差中位數從 31.6% 降到 11.2%**，MeshGraphNet 也從 54% 降到 36%。

### 5.2 結論

- **同樣的資料、同樣的輸入輸出，GeoTransolver 明顯比 MeshGraphNet 好**：test 位移 R² 0.942 vs 0.666、應力 R² 0.851 vs 0.555，100 筆 test 裡 90 筆位移誤差較小；GeoTransolver 參數多 3 倍，但每個 epoch 反而快 40%。
- **為什麼 MeshGraphNet 欠擬合**：one-shot 要從 t0 的網格一次猜出整條變形軌跡，關鍵是「致動器推在哪、板會怎麼彎」這種**全域**關係。GeoTransolver 每一層都能透過共用的 context `C_x` 看到整個幾何跟致動器行程；MeshGraphNet 的 message passing 每一步只往外傳一跳，15 步在約 1,000 節點的四面體網格上還是偏局部，致動器行程又只是每個節點特徵的一部分，所以連訓練資料都擬合不好（train 50%）。資料變多對它的幫助也比較小。
- **資料量是 GeoTransolver 的主要瓶頸**：100 → 1,000 筆，test 誤差減半、過擬合消失。
- **還能怎麼進步**：GeoTransolver 驗證誤差在 epoch 60 還在下降，可以訓練更久；位移最大的那段（400 mm 以上）仍低估，可以把位移用致動器行程做尺度化、或給每個節點「到固定端 / 到致動器的距離」當特徵；固定端跟致動器的位置也可以直接設成已知值（硬約束，見下方說明）。MeshGraphNet 若要改善，需要更多 message-passing 步數、或加上全域（多尺度）的連結。
- **應力換成 MPa 有效**：跟 bumper beam 不同，這裡加了應力目標後位移並沒有被拖垮。

> **關於固定端的硬約束**：可以在 `rollout.py` 的 one-shot forward 裡把位置殘差乘上 `(1 − is_handle)`，讓固定節點的位移精確為 0（`is_handle` 在 datapipe 裡被正規化過，要先用 `feature_stats` 還原成 0/1）；致動器節點也可以直接用已知的軌跡（沿行程向量等速到 step 360，再退回原位）取代模型輸出。實測小規模模型在固定端的預測位移只有 0.2~0.6 mm（板的誤差是 7~12 mm），所以這兩項主要是讓輸出在物理上一致，對誤差數字的改善很小。

---

## Part 6 — 改善模型：一次一個改動的實驗

Part 4~5 的 GeoTransolver 是 **baseline**。之後照 [`experiments/TRAINING_PLAN.md`](experiments/TRAINING_PLAN.md) 一項一項試改善方法，過程、指令、每一項的結果都在 [`experiments/EXPERIMENT_LOG.md`](experiments/EXPERIMENT_LOG.md)。規則：

- **一次只改一件事**，其他設定跟 baseline 完全一樣（同樣架構、60 epoch），才知道改善來自哪裡。
- **用 validation 選、用 test 報**：要不要保留一個改動只看 val（100 筆）；test 不拿來挑模型。
- 比較一律用**最後一個 epoch** 的 checkpoint（用 val/MSE 自動選的「最佳」checkpoint 跟相對誤差不一致，見 6.3）。
- 評估只算指標、不寫 VTU（`export_pred_vtu.py --no_vtu`，每個模型約 1 分鐘），每個 split 另外算合併的 R²（`summary_<model>.json`）。

### 6.1 各實驗結果

| 實驗 | 改了什麼 | val 位移 (%) | val 應力 (%) | 判定 |
|---|---|---|---|---|
| baseline | 1,000 筆、60 epoch | 23.85 | 31.23 | — |
| G1 | 用 val/MSE 最佳的 checkpoint | 23.62 | 31.74 | 無實質改善 |
| G2 | 訓練 1,000 → 1,200 筆（`train.tfrecord` 其實有 1,200 筆） | 23.43 | 30.52 | 些微改善 ✔ |
| G3 | 每個節點加「到固定端 / 到致動器的距離」特徵 | **22.60** | **29.36** | 小幅改善 ✔ |
| G4 | 輸出殘差乘上致動器行程長度（學「位移 ÷ 行程」） | 22.67 | 30.91 | 小幅改善 ✔ |
| G5 | 硬約束：固定端位移 = 0、致動器走已知軌跡 | 24.21 | 31.56 | 精度不變，物理一致 ✔ |
| G6 | y 方向鏡射增強（2,000 筆） | 26.38 | 34.97 | 變差 ✘ |
| G7 | dropout 0.1 + weight decay 1e-4 → 1e-2 | 23.45 | 30.41 | 些微改善 ✔ |
| F1 | G2 + G3 + G4 + G5 | 20.94 | 29.01 | |
| **F1b（最終）** | **F1 + G7** | **20.39** | **27.99** | **選用** |
| M1（MeshGraphNet） | message passing 15 → 30 步、hidden 128 → 256（參數 ×7.7） | 50.60（baseline 49.74） | 51.26 | 無改善 ✘ |

（實心 = val、斜線 = test、虛線 = baseline 的 val）

![Displacement error per experiment](experiments/experiments_disp.png)

![von Mises stress error per experiment](experiments/experiments_stress.png)

### 6.2 最終模型（F1b）

| | baseline | **F1b** |
|---|---|---|
| val 位移 平均 / 中位數 (%) | 23.85 / 18.24 | **20.39 / 15.50** |
| val 應力 平均 (%) | 31.23 | **27.99** |
| test 位移 平均 / 中位數 (%) | 21.77 / 14.63 | **18.44 / 11.02** |
| test 位移 R² | **0.942** | 0.935 |
| test 應力 平均 (%) / R² | 29.59 / 0.851 | **25.51 / 0.885** |

同樣的架構、同樣 60 epoch，**val 位移誤差降 3.5 個百分點（相對 15%）、test 位移中位數 14.6 → 11.0%、test 應力 29.6 → 25.5%**。唯一沒變好的是 test 位移 R²（0.942 → 0.935）：R² 由變形最大的幾筆主導，最大的那筆（`run1195`，最大位移 596 mm）還是被低估。

![R² scatter, final GeoTransolver, test set](figures/r2_scatter_test_geotransolver_final.png)

最終模型的預測也匯出成完整的 VTU（`data_full/compare_vtu/predict_geotransolver_final/`、`metrics_geotransolver_final.csv`），Part 4 的柱狀圖已經加上最終模型（綠色）。同一筆 `run1110` 的動圖：

![run1110 true / pred / error, final GeoTransolver](figures/run1110_geotransolver_final_true_pred_error.gif)

重現最終模型：

```powershell
# 額外資料：200 筆訓練 + train1200（hard link）、距離特徵
..\..\..\.venv\Scripts\python.exe dataset_generation\make_experiment_data.py --extra_train --distances
# 訓練（model=geotransolver_one_shot_plate 是 rollout.GeoTransolverOneShotPlate：行程尺度化 + 硬約束）
..\..\..\.venv\Scripts\python.exe train.py --config-name=deforming_plate_geotransolver hydra.run.dir=./experiments/F1b/outputs `
  "training.raw_data_dir=`${hydra:runtime.cwd}/data_full/vtk/train1200" training.num_training_samples=1200 `
  "datapipe.static_features=[is_obstacle,is_handle,dist_handle,dist_obstacle]" model=geotransolver_one_shot_plate `
  model.functional_dim=7 model.stroke_scale=true model.hard_bc=true +model.dropout=0.1 training.optimizer_weight_decay=0.01
# 匯出
..\..\..\.venv\Scripts\python.exe post_processing\export_pred_vtu.py --run_dir experiments\F1b\outputs --tag geotransolver_final
```

### 6.3 學到的

1. **單一改動各自只帶來 0.4~1.4 個百分點，但合在一起大致可以疊加**（F1b 比 baseline 降 3.5 個百分點）。
2. **用 val/MSE 自動選 checkpoint 不可靠**（G1、G5）：val/MSE 是正規化後的位置跟應力混在一起、所有節點所有 frame 一起算的，跟我們報告的「每筆 run 的相對誤差」不一致。G5 用它選到 epoch 26，位移誤差 27% vs 最後一個 epoch 24%；G4 也因此一開始被誤判。
3. **幾何增強要留在測試資料的分佈裡**（G6）：所有板都在 y = 0~0.5 m，對 y = 0 鏡射後的副本落在測試時不會出現的區域，正規化的 y 標準差也被拉成兩倍。對板中線鏡射（y → y_max − y）才是對的做法。
4. **MeshGraphNet 的瓶頸在架構**（M1）：參數多 7.7 倍、message passing 多一倍，train 從 50% 降到 45%，val / test 沒有變好。局部的 message passing 不適合 one-shot 需要的全域關係；要改善得加多尺度 / 全域節點，或改成逐步預測。
5. 每個設定只訓練一次（沒有重複不同 seed），0.5 個百分點左右的差異可能在隨機波動範圍內。

---

## 檔案總覽

完整的資料夾地圖在 [`README.md`](README.md)。主要部分：

```
deforming_plate_surrogate/
├── README.md                                     資料夾地圖
├── DEFORMING_PLATE_REPRODUCTION.md               本文件
├── dataset_generation/
│   ├── raw/                          完整 tfrecord（11.5 GB）+ meta.json    (Part 2.1)
│   ├── tfrecord_io.py、convert_to_vtp.py                                    (Part 2.3)
│   ├── make_experiment_data.py       改善實驗用的額外資料
│   ├── global_features.json          每筆的致動器行程
│   └── runs.json                     run -> split、來源 record、frame 對應的 step
├── conf/deforming_plate_geotransolver.yaml、deforming_plate_mgn.yaml        (Part 3)
├── train.py / inference.py / datapipe.py / rollout.py / vtp_reader.py / utils.py   （從 bumper beam 複製）
├── data_full/
│   ├── vtk/{train,val,test}/runN.vtp                                        (Part 2.3)
│   │   （另有 train_extra/、train1200/、train_mirror/ 給改善實驗用）
│   └── compare_vtu/
│       ├── comsol/<split>/runN/                  真值 VTU                   (Part 2.4)
│       ├── predict_geotransolver/<split>/runN/   預測 VTU                   (Part 4.1)
│       ├── predict_mgn/<split>/runN/
│       ├── metrics_geotransolver.csv、metrics_mgn.csv
│       └── r2_scatter_*.png、error_bars_*.png                               (Part 4.1、4.2)
├── outputs_geotransolver/、outputs_mgn/          baseline 訓練：checkpoint、stats、TensorBoard、log
├── experiments/                                  改善實驗：TRAINING_PLAN.md、EXPERIMENT_LOG.md、各實驗輸出
├── figures/                                      本文用的圖；gifs/ 是動圖   (Part 4.3)
├── post_processing/   export_vtu.py、export_pred_vtu.py、plot_r2_scatter.py、plot_error_bars.py、make_compare_gif.py
├── third_party/torch_scatter_shim/               純 PyTorch 的 torch_scatter 替代品   (Part 1)
├── archive_small_100/                            第一次小規模實驗：100 / 5 / 20 筆、300 epoch（Part 5 比較）
└── demo/deforming_plate_tutorial.ipynb、build_notebook.py
```
