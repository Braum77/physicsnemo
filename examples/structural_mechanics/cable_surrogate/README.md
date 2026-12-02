# 纜線代理模型（Cable Surrogate）

用 OpenRadioss 梁元素模擬機器人操作纜線（異向性：彎曲、扭轉、軸向剛度各自獨立；之後加塑性），訓練 PhysicsNeMo 逐步預測模型，目標是給機器人模擬即時又比物理引擎更真實的纜線行為。

| 想看 | 檔案 |
|---|---|
| 起步實驗計畫（清單） | [`PLAN.md`](PLAN.md) |
| 實驗紀錄 | [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) |

**目前狀態**：計畫擬定，尚未開始。

流程沿用 [`../bumper_beam`](../bumper_beam)（OpenRadioss DoE → 批次模擬 → 轉檔 → PhysicsNeMo 訓練 → 評估），使用同一個 PhysicsNeMo `.venv`。
