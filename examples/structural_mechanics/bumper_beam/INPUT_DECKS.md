# OpenRadioss Input Decks

This page explains the two OpenRadioss input files in `dataset_generation/templates/` that every simulation in the dataset is built from. It is a companion to [BUMPER_BEAM_REPRODUCTION.md](BUMPER_BEAM_REPRODUCTION.md) (Part 2).

| File | Role | Read by |
|---|---|---|
| [`Bumper_Beam_AP_meshed_0000.rad`](dataset_generation/templates/Bumper_Beam_AP_meshed_0000.rad) | **Starter deck**: the model itself (what is simulated) | `starter_linux64_gf` (model checks and initialization) |
| [`Bumper_Beam_AP_meshed_0001.rad`](dataset_generation/templates/Bumper_Beam_AP_meshed_0001.rad) | **Engine deck**: run control and output (how it is simulated) | `engine_linux64_gf` (explicit time integration) |

A run executes the starter first, then the engine.

> **License**: the file headers state that the model is © 2022 Altair Engineering Inc. and licensed under **CC BY-NC 4.0** (non-commercial use only). Keep this in mind before redistributing the decks or the generated dataset, or using them commercially.

---

## Starter deck: `_0000.rad` (~28,600 lines)

The model is a steel bumper beam with two crash boxes, impacting a rigid cylindrical pole at 5 m/s.

![Starter deck model: parts, spot welds, rigid body nodes, pole and initial velocity](figures/input_deck_model.png)

Both figures on this page are drawn directly from `_0000.rad` by [`figures/make_input_deck_figures.py`](figures/make_input_deck_figures.py) (13,832 nodes, 13,626 shell elements in 14 parts, 78 spot welds).

| Content | Keyword | In this model |
|---|---|---|
| Unit system | `/BEGIN` | kg, mm, ms |
| Node coordinates | `/NODE` | Most of the file's lines |
| Elements | `/SHELL`, `/SH3N` | Quad and triangle shell elements |
| Parts | `/PART` | `BumperBeam_upper/mid/lower/front/rear` and `crash_box_upper/lower`, each in two sets (part IDs 4–10 and 15–21), plus `CONNECTION_SPOTWELD` |
| Materials | `/MAT/PLAS_JOHNS` | Johnson–Cook elasto-plastic steels: DP600, DP1000 |
| Failure | `/FAIL/BIQUAD` | Material failure criterion |
| Shell properties | `/PROP/SHELL` | Thickness and integration settings |
| Spot welds | `/PROP/SPR_BEAM` + `/INTER/TYPE2` | Spring elements tied to the sheets, joining the parts |
| Contact | `/INTER/TYPE7` | All-vs-all contact, so sheets don't pass through each other as they crush |
| Vehicle mass | `/RBODY` | `Body_in_White`: a 500 kg rigid body representing the rest of the car behind the crash boxes |
| Boundary conditions | `/BCS` | Constrains degrees of freedom of a node group |
| Initial velocity | `/INIVEL` | vx = −5 mm/ms (= 5 m/s ≈ 18 km/h) |
| Gravity | `/GRAV` | Along Z |
| Impactor | `/RWALL/CYL` | Rigid cylindrical wall (pole), diameter 254 mm, friction 0.2 |
| Time-history output | `/TH/...` | Rigid-wall force, rigid body, section force, accelerometer curves (written to the T01 file) |

### What the DoE changes

`generate_dataset.py` ([`modify_radioss_file()`](dataset_generation/generate_dataset.py#L44-L211)) copies `_0000.rad` for each run and changes only four keywords:

| Keyword | Change | DoE parameter | Code | Deck |
|---|---|---|---|---|
| `/NODE` | Multiply (x, y, z) by the geometry scale (sx, sy, sz) | `geo_scale_*` | [L148-L167](dataset_generation/generate_dataset.py#L148-L167) | [L70](dataset_generation/templates/Bumper_Beam_AP_meshed_0000.rad#L70) |
| `/PROP/SHELL` | Multiply the shell thickness by the thickness scale | `thickness_scale` | [L169-L191](dataset_generation/generate_dataset.py#L169-L191) | [L27840](dataset_generation/templates/Bumper_Beam_AP_meshed_0000.rad#L27840) |
| `/INIVEL` | Replace the velocity components | `velocity_*` | [L193-L208](dataset_generation/generate_dataset.py#L193-L208) | [L28294](dataset_generation/templates/Bumper_Beam_AP_meshed_0000.rad#L28294) |
| `/RWALL` | Replace the wall diameter and origin | `rwall_diameter`, `rwall_origin_*` | [L105-L146](dataset_generation/generate_dataset.py#L105-L146) | [L28504](dataset_generation/templates/Bumper_Beam_AP_meshed_0000.rad#L28504) |

![Top view with the DoE parameters](figures/input_deck_topview.png)

Everything else (materials, contact, spot welds, vehicle mass) is identical across all 135 runs.

See [DECK_MODIFICATION.md](DECK_MODIFICATION.md) for a code walkthrough of how each keyword is modified.

---

## Engine deck: `_0001.rad` (18 lines)

```
/RUN/Bumper_Beam_AP_meshed/0/
                 100          <- simulate until t = 100 ms
/VERS/2022
/ANIM/DT
0.000000 2.000000             <- write an ANIM file every 2 ms from t = 0 -> 51 files
/ANIM/SHELL/VONM              <- also store von Mises stress in the ANIM files
/ANIM/SHELL/EPSP              <- also store plastic strain in the ANIM files
/DT/NODA/CST/0
0.9 0.001                     <- nodal time-step control: scale factor 0.9, minimum time step 0.001 ms
/PRINT/-100/55                <- listing/screen output frequency
/TFILE/0
0.100000                      <- write time-history curves (T01) every 0.1 ms
```

This file is the same for every run and is copied unchanged.

The training data comes from the `/ANIM` output: one frame every 2 ms gives the 51 time steps (`num_time_steps: 51`). `VONM` and `EPSP` are the fields used as the stress and plastic strain targets in Part 6 of the reproduction guide.

The engine deck has been changed from the official example to write ANIM output. An engine deck with only `/H3D/DT` does not produce the ASCII ANIM files (`*A001`, `*A002`, ...) that `anim_to_vtk` needs, so keep `/ANIM/DT` if you replace this deck with your own.
