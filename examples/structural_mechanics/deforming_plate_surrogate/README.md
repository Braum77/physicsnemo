# Deforming Plate 代理模型（GeoTransolver vs. MeshGraphNet）

DeepMind deforming_plate 資料集（COMSOL，剛性致動器推壓超彈性板，四面體網格），用跟 `bumper_beam` 同一條 pipeline 訓練兩個 one-shot 代理模型並比較。

**從這裡開始**

| 想看 | 檔案 |
|---|---|
| 完整流程、指令、結果、結論 | [`DEFORMING_PLATE_REPRODUCTION.md`](DEFORMING_PLATE_REPRODUCTION.md) |
| 同樣內容的可執行教學（含所有輸出） | [`demo/deforming_plate_tutorial.ipynb`](demo/deforming_plate_tutorial.ipynb) |
| 改善模型的計畫（清單）跟每個實驗的紀錄 | [`experiments/TRAINING_PLAN.md`](experiments/TRAINING_PLAN.md)、[`experiments/EXPERIMENT_LOG.md`](experiments/EXPERIMENT_LOG.md) |

**目前結果**（test 100 筆，板節點）：最終 GeoTransolver（`experiments/F1b`，1,200 筆訓練 + 距離特徵 + 行程尺度化 + 硬約束 + 正則化）位移誤差 **18.4%**（中位數 11.0%）、應力 25.5%；baseline GeoTransolver 21.8%、MeshGraphNet 50.5%。改善實驗的過程跟結果見 `experiments/`，摘要在重現指南 Part 6。

## 資料夾地圖

```
deforming_plate_surrogate/
├── README.md                        本檔：資料夾地圖
├── DEFORMING_PLATE_REPRODUCTION.md  重現指南（中文）
├── requirements.txt
│
├── train.py  inference.py  datapipe.py  rollout.py  vtp_reader.py  utils.py
│                                     pipeline 程式（從 bumper beam 複製；rollout.py 另加了
│                                     GeoTransolverOneShotPlate，train.py 另加了最佳 checkpoint）
├── conf/
│   ├── deforming_plate_geotransolver.yaml   實驗設定：GeoTransolver
│   ├── deforming_plate_mgn.yaml             實驗設定：MeshGraphNet
│   └── model/ datapipe/ reader/ training/ inference/
│                                     共用設定；model/geotransolver_one_shot_plate.yaml 給 G4/G5
│
├── dataset_generation/
│   ├── raw/                          DeepMind 原始 tfrecord（11.5 GB）+ meta.json
│   ├── tfrecord_io.py                不用 TensorFlow 讀 tfrecord
│   ├── convert_to_vtp.py             tfrecord -> data_full/vtk/*.vtp
│   ├── make_experiment_data.py       實驗用資料：train_extra/train1200、距離特徵、鏡射資料
│   ├── global_features.json          每筆的致動器行程（模型的全域輸入）
│   ├── runs.json                     run 名稱 -> split、tfrecord 第幾筆、frame 對應的 step
│   └── actuator_profile.json         致動器在 51 個 frame 的行程比例（G5 用）
│
├── data_full/
│   ├── vtk/                          訓練 / 推論的輸入（每筆一個 VTP，51 frame）
│   │   ├── train/ (1000)  val/ (100)  test/ (100)    baseline 用的切分
│   │   ├── train_extra/ (200)        train.tfrecord 第 1000~1199 筆（G2）
│   │   ├── train1200/ (1200)         train + train_extra 的 hard link（G2）
│   │   └── train_mirror/ (2000)      train + y 方向鏡射的副本（G6）
│   └── compare_vtu/                  給 ParaView 跟比較用（baseline 模型）
│       ├── comsol/<split>/runN/                  真值 VTU（runN.pvd + vtu/）
│       ├── predict_geotransolver/<split>/runN/   GeoTransolver 預測 VTU
│       ├── predict_mgn/<split>/runN/             MeshGraphNet 預測 VTU
│       ├── predict_geotransolver_final/<split>/runN/   最終 GeoTransolver（F1b）預測 VTU
│       ├── metrics_geotransolver.csv  metrics_mgn.csv     每筆 run 的誤差 (%)
│       └── r2_scatter_*.png  error_bars_*.png
│
├── outputs_geotransolver/  outputs_mgn/   baseline 的訓練資料夾：checkpoints/、stats/、
│                                          tensorboard_logs/、train.log、console.log
├── experiments/                      改善實驗（見 TRAINING_PLAN.md）
│   ├── TRAINING_PLAN.md  EXPERIMENT_LOG.md
│   ├── baseline/                     baseline 的 val / test 指標（含 R²）
│   ├── G1/epoch_<N>/                 baseline 各 checkpoint 的 val 指標
│   ├── G2/ … G7/  M1/  F1/  F1b/      outputs/（訓練資料夾）+ console.log + 指標；F1b = 最終模型
│   └── experiments_disp.png  experiments_stress.png   各實驗比較圖
│
├── post_processing/
│   ├── export_vtu.py                 真值 -> compare_vtu/comsol/
│   ├── export_pred_vtu.py            checkpoint -> 預測 VTU + metrics（--no_vtu 只算指標）
│   ├── plot_r2_scatter.py  plot_error_bars.py  make_compare_gif.py
│   └── make_true_pred_error_gif.py  per_field_mse.py
├── figures/                          指南跟 notebook 用的圖；gifs/ = 前 20 筆 test 的動圖
├── demo/                             deforming_plate_tutorial.ipynb + build_notebook.py
├── third_party/torch_scatter_shim/   純 PyTorch 的 torch_scatter 替代品（已裝進 .venv）
└── archive_small_100/                第一次小規模實驗（100 / 5 / 20 筆）的完整結果
```

**常用指令**（都在本資料夾下執行，用 repo 根目錄的 `.venv`）：

```powershell
..\..\..\.venv\Scripts\python.exe train.py --config-name=deforming_plate_geotransolver
..\..\..\.venv\Scripts\python.exe post_processing\export_pred_vtu.py --run_dir outputs_geotransolver
..\..\..\.venv\Scripts\python.exe post_processing\export_pred_vtu.py --run_dir outputs_geotransolver --splits val,test --no_vtu --compare_dir experiments\<id>
```
