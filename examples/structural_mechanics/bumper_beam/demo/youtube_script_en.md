# YouTube Script — Bumper Beam Crash Surrogate with GeoTransolver

**Notebook:** `demo/bumper_beam_pipeline_tutorial.ipynb` (80 cells)
**Target length:** about 20 minutes: about 2,150 spoken words (15 to 16 minutes at 135 to 145 words per minute) plus about 4 minutes of screen time for GIFs, plots and scrolling

How to use this script:

- **[SCREEN]** is what to show. Cell numbers count from 0 at the top of the notebook (the title cell is Cell 0).
- **SAY** is the narration, written to be read out loud.
- Times are cumulative targets. If you run long, the Part 2 extras (Cells 11–14, 17–18) and Part 8 are the easiest places to trim.

---

## 0:00 — Intro (Cell 0)

**[SCREEN]** Cell 0: the title and the pipeline block. Then scroll to the bottom and show the pipeline figure in the Summary for a few seconds.

**SAY**
Crash simulations are expensive. One run of this bumper beam takes about twenty minutes on my desktop, and a design study needs hundreds of them. So in this video I build a neural surrogate: a model that predicts the whole 100-millisecond crash, for every node of the mesh, in one forward pass.

Everything here is open source. OpenRadioss replaces LS-DYNA, NVIDIA PhysicsNeMo-Curator turns the results into training data, and the model is GeoTransolver from PhysicsNeMo.

One important point before we start: this notebook uses only real results. No demo data and no toy model. Every number you'll see comes from 135 finished simulations and the real training runs. Here's the whole pipeline on one page; we'll walk through it from top to bottom.

---

## 0:55 — Part 1: Environment (Cells 1–2)

**[SCREEN]** Cell 1: the version table.

**SAY**
The setup uses two Python environments. OpenRadioss only ships Linux binaries, so the simulations and the Curator ETL run in WSL on Ubuntu. Training needs CUDA, which is easiest in native Windows Python.

Two traps cost me time. First, the main branch of PhysicsNeMo-Curator no longer has the crash ETL, so use the tag `PNM-25.11-Compatible`. Second, the pip release of PhysicsNeMo is too old for this GeoTransolver, so install the repo in editable mode.

**[SCREEN]** Cell 2: run it and point at the output.

**SAY**
This first cell checks that `physicsnemo` really comes from my local source and not from a pip copy, and that CUDA works. I'm on an RTX 4060 Ti with 8 gigabytes, so you don't need a big GPU for this.

---

## 1:45 — Part 2: Generate the CAE dataset (Cells 3–18)

**[SCREEN]** Cell 3, then Cell 4 with the printed engine deck.

**SAY**
The base model is the official OpenRadioss bumper beam example. Units are kilogram, millimetre, millisecond.

The engine deck needs one easy-to-miss setting: `/ANIM/DT`. The H3D output alone doesn't write the ANIM files that the converters need. With an output every 2 milliseconds over 100 milliseconds, we get 51 frames per run. I also ask for von Mises stress and plastic strain; we'll need those in Part 6. The cell confirms all three keywords are there.

**[SCREEN]** Cell 5: the DOE table. Then Cell 6 and its output.

**SAY**
The design of experiments is a full factorial: 5 geometry scales, 3 impact velocities, 3 thickness scales, and 3 positions of the rigid wall. That's 135 runs. Cell 6 imports the same setup that the generator script uses and shows the real `summary.csv`, one row per run.

**[SCREEN]** Cell 7: the branch diagram, then the CPU explanation.

**SAY**
Each run goes starter, then engine, and then the ANIM frames are converted twice, in two independent branches. One branch makes d3plot files, the format Curator reads. The other makes VTK files, which keep the stress and strain fields that the d3plot conversion drops.

On parallel jobs: my CPU is an i5-13400F with 10 physical cores. I run 5 jobs with 2 threads each, so 5 times 2 is 10. Count physical cores, not threads; Hyper-Threading doesn't help a floating-point-bound solver. Six jobs gave the same throughput as five, so five is where the machine saturates. Alone, a run takes about 450 seconds; with five in parallel each takes about 1,200, and the whole batch takes 8 to 10 hours.

**[SCREEN]** Cell 8: the check summary and the table.

**SAY**
After 10 hours you want proof that nothing broke. This cell checks every run folder: normal termination in the engine log, 51 ANIM frames, 51 VTK frames, and the d3plot files. All 135 pass.

**[SCREEN]** Cell 9, then Cell 10.

**SAY**
For ParaView, I export the ground truth as VTU files, one file per frame plus a PVD index, so ParaView opens each run as a time series. One note: this export reads the Curator output, so on a fresh setup you run it after Part 3. I show it here because it's the best way to look at the data early.

**[SCREEN]** Cell 11, then Cell 12: let each of the three GIFs play.

**SAY**
To understand the DOE, I take the baseline run and change one variable at a time: five geometries, three thicknesses, three wall positions. The gray cylinder is the rigid wall, and the colour is displacement.

Look at the geometry row: the beam that is twice as long wraps further around the wall, so its ends move the most. In the thickness row, the thin beam at 0.7 deforms the most and the thick one at 1.3 the least. And in the wall row, moving the wall off-centre moves the point of impact, so the bend is no longer symmetric.

**[SCREEN]** Cell 13, then Cell 14. Optional: cut to ParaView with `doe_11cases.pvd` open and press Play.

**SAY**
The same 11 cases are also written to one combined PVD file, laid out in a grid, so you can open them all at once in ParaView and play them together.

**[SCREEN]** Cells 15 and 16.

**SAY**
Two small preparation steps before the ETL. Curator only finds a run if the file is named exactly `d3plot`, so a script renames them; with the original names Curator finds zero runs and doesn't report an error. And the DOE parameters go into `global_features.json`. The count shows a balanced design: every velocity, thickness and wall level appears in 45 runs.

**[SCREEN]** Cell 17, then Cell 18.

**SAY**
So what does Curator actually read? Only four arrays from the d3plot: coordinates, displacements, the shell connectivity, and part IDs. It then removes the nodes that never move, the rigid wall, which takes the mesh from 13,882 to 13,675 nodes. Cell 18 sorts the files of one run folder by who uses them: of 197 megabytes, Curator reads less than a quarter.

---

## 7:40 — Part 3: Curator ETL (Cells 19–22)

**[SCREEN]** Cell 19, then Cell 20 and its output.

**SAY**
The ETL itself is one command and takes 44 seconds for all 135 runs. Set the time step to 0.002, because Curator doesn't read the simulation time; it only uses this number for the labels.

Cell 20 follows run1 through the ETL: 52 d3plot files go in, one VTP file of about 15 megabytes comes out. Inside: 13,675 nodes, 13,626 shell cells, and 51 displacement fields, one per frame. The stress and strain arrays you see here are not from Curator; Part 6 adds them.

**[SCREEN]** Cell 21, then Cell 22.

**SAY**
Then the split: 121 training runs, 5 validation and 9 test. The test set is run91 to run99. Remember that, because it matters a lot later.

---

## 8:30 — Part 4: Training (Cells 23–39)

**[SCREEN]** Cell 23, then Cell 24: the config output.

**SAY**
The experiment is defined in one Hydra config. The model gets three global features: impact velocity, thickness scale and wall position. Geometry scale isn't one of them, because it's already in the node coordinates.

**[SCREEN]** Cell 25, then Cell 26.

**SAY**
This cell builds the dataset with the same classes `train.py` uses. One sample has 13,675 nodes with xyz coordinates at time zero, and the target is 50 future steps per node. Note the `validation` split here: it loads the normalisation stats from training instead of overwriting them.

**[SCREEN]** Cell 27: the input/output figure, then the architecture figure. Point at the left and right columns of the first figure.

**SAY**
Now the model. GeoTransolver one-shot predicts all 50 future steps in one forward pass. Read this diagram from the bottom up. On the left, everything that describes the run as a whole, the geometry and the three load parameters, is compressed into one fixed-size context: 8 heads, 128 slices. Its size doesn't depend on the number of nodes. On the right, each node keeps its own token and is never compressed, because we need a separate trajectory for every node. Every one of the six GALE layers reads the shared context through cross-attention.

**[SCREEN]** Cell 28, then Cells 29 and 30.

**SAY**
Cell 28 loads the trained checkpoint: 7.2 million parameters, and the output shape matches the target. Then I check the diagram against the real model with forward hooks: the context is 8 by 128 by 128, each node token is 320 wide, and the prediction is 13,675 nodes by 50 steps by 5 channels. The diagram isn't just a drawing; these are the real shapes.

**[SCREEN]** Cell 31: the training command and known problems. Then Cell 32.

**SAY**
Training is one command. Three Windows gotchas: use absolute paths, because Hydra changes the working directory; set the dataloader workers to zero; and in PowerShell, nothing may follow the backtick at the end of a line. I trained two models: position only, and position plus stress and strain. An epoch takes about 20 seconds.

**[SCREEN]** Cell 33, Cell 34 (loss plots), Cell 35, Cell 36 (per-step plot).

**SAY**
These are the real TensorBoard curves, training loss and validation error. The second plot shows the validation error per rollout step: it grows with time, because later frames have larger deformation.

**[SCREEN]** Cell 37, Cell 38: the rendered image.

**SAY**
During training, `train.py` also logs a ground truth, prediction and error image at every validation, so you can see the model learn. This is that image for the final checkpoint.

**[SCREEN]** Cell 39.

**SAY**
You can even watch live GIFs while training runs. And the practical lesson: with 121 runs, the validation error plateaus within a few hundred epochs. Watch the curves and stop early.

---

## 12:10 — Part 5: Inference and visualisation (Cells 40–62)

**[SCREEN]** Cell 40: the two-model table.

**SAY**
Now the results. I take both models through exactly the same steps, first the position-only model, then the stress model, and then put them side by side. Cell 40 shows the commands, and the error measure: the relative L2 error in percent over all nodes and all 50 frames.

**[SCREEN]** Cell 41.

**SAY**
This cell defines the shared steps as functions: export, error table, error over time, and animations. So both models really go through the same code.

**[SCREEN]** Cells 42–45: export output, then the table and bar chart.

**SAY**
Model A, position only, at epoch 200. Its predictions for all 135 runs are exported as VTU files you can open in ParaView. The displacement error is 12.7 percent on train and 13.6 on test, so the train and test errors are nearly the same.

**[SCREEN]** Cells 46–47: the error-over-time plot.

**SAY**
Over time, the mean position error rises during the impact and then stays at about 9 to 10 millimetres.

**[SCREEN]** Cells 48–49: let the run91 GIF play.

**SAY**
And here's a test run. Left is OpenRadioss, middle is the prediction, right is the error, drawn on the true shape. The prediction follows the shape of the crash, and the right column shows where the remaining error is.

**[SCREEN]** Cells 50–53: export output, then the table and bar chart.

**SAY**
Model B also predicts stress and plastic strain, trained for 1,500 epochs. On the training runs its displacement error is just 3.7 percent, far better. But on test it is 42.9 percent. Stress is at 59 percent and plastic strain at 135.

**[SCREEN]** Cells 54–55: the error-over-time plot.

**SAY**
Over time, its error keeps growing, to 28 millimetres on average at 100 milliseconds.

**[SCREEN]** Cells 56–57: let the 3-by-3 GIF play.

**SAY**
The animation now has three rows: displacement, von Mises stress and plastic strain. Plastic strain is zero almost everywhere, so the error column is where you see what's going on.

**[SCREEN]** Cells 58–59.

**SAY**
This script splits the error by field, because the single loss in the training log mixes all of them together.

**[SCREEN]** Cell 60, Cell 61 (table, bar chart, overlaid curves), Cell 62.

**SAY**
Side by side, it's clear. The stress model fits training better but is three times worse on test: it overfits. The position-only model wins on all nine test runs. And over time, both start equal, but after about 10 milliseconds the stress model drifts away. So adding stress and strain targets cost us displacement accuracy on new cases.

---

## 15:50 — Part 6: Stress and plastic strain (Cells 63–69)

**[SCREEN]** Cell 63, then Cell 64.

**SAY**
Where does the stress data come from? Curator doesn't read stress, and the d3plot conversion writes it as zeros. But the VTK files from Part 2 still have it. This is the last frame of run1: maximum von Mises stress 0.61 gigapascal.

**[SCREEN]** Cell 65, then Cell 66.

**SAY**
So a script copies those values into the Curator files, matching elements by ID, because the VTK cell order is different. Cell 66 verifies it: all 135 files have all 51 frames, and the maximum stress matches the source exactly.

**[SCREEN]** Cell 67, Cell 68 (sweep table and three plots), Cell 69.

**SAY**
The config change is just two targets and a larger output. Then I evaluate every saved checkpoint. Plastic strain converges smoothly. Stress stays in a narrow band. But position gets worse and noisier the longer the stress model trains, while the position-only model converges cleanly. The likely cause is the loss: one MSE over all five channels, where position is normalised but stress and strain keep their raw scale. Training longer doesn't fix it; the loss needs per-channel weights or normalisation.

---

## 17:00 — Part 7: Results (Cells 70–72)

**[SCREEN]** Cell 70, Cell 71, then Cell 72: the R² table, the scatter plots and the two GIFs.

**SAY**
Part 7 gives the summary numbers. With R² per node on the final state of the test runs, the position-only model reaches 0.98. The stress model drops to 0.64 for displacement, and its stress and strain predictions have no skill on test. One warning: don't compute R² on absolute coordinates; the beam is two metres long, so even predicting no deformation at all gives an R² of 0.9999.

---

## 17:50 — Part 8: Related work (Cell 73)

**[SCREEN]** Cell 73: the comparison table, then the results tables.

**SAY**
A 2026 paper, Gulakala and Stoffel, also builds a graph surrogate, called DI-GNN, for an aluminium bumper. On the final state, my position-only model gets an RMSE of 10.4 millimetres against their best of 12.8. But the cases are different: Abaqus versus OpenRadioss, changing cross-sections versus scaling, and no separate test set in the paper. So these numbers are not directly comparable.

---

## 18:20 — Part 9: Three models (Cells 74–78)

**[SCREEN]** Cell 74: the setup table. Cell 75: the summary table. Cell 76: the three comparison figures.

**SAY**
So I tested it myself: same data, same task, three models. GeoTransolver, MeshGraphNet, and my re-implementation of DI-GNN from the paper. On the test set, GeoTransolver has 14.5 percent error, MeshGraphNet 20.4, and DI-GNN 31.

**[SCREEN]** Cell 77: the parameter table. Then Cell 78.

**SAY**
And here's why the test set is so hard. All nine test runs are the wide geometry at the low speed, and that combination never appears in training. So this is an extrapolation test. Inside the training distribution, all three models are good, and DI-GNN gets there with a twentieth of the parameters. For an unseen combination, GeoTransolver's global context is the most robust. Each model was trained once, so trust the big gaps, not differences of a few percent.

---

## 19:30 — Summary and outro (Cell 79)

**[SCREEN]** Cell 79: the folder tree, then the pipeline figure, zoomed in.

**SAY**
That's the whole pipeline: 135 OpenRadioss runs, the Curator ETL, a GeoTransolver surrogate that predicts the full crash in one pass, and an honest look at where it fails. Three takeaways. Predict only what you need: the position-only model is the most accurate. Mixed targets need a better loss. And check what your test set really tests.

Every file in this tree is in the repository, so you can reproduce all of it. Thanks for watching.

---

## Appendix — Every cell at a glance

| Cell | Type | Part | What it shows |
|---|---|---|---|
| 0 | MD | Intro | Title, pipeline, 135 runs, real results only |
| 1 | MD | 1 | Software versions, two Python environments, known problems |
| 2 | Code | 1 | Checks local PhysicsNeMo source, CUDA, GPU |
| 3 | MD | 2.1 | Base model, units, `/ANIM/DT`, 51 frames |
| 4 | Code | 2.1 | Prints the engine deck, checks 3 keywords |
| 5 | MD | 2.2 | DOE table, 135 runs |
| 6 | Code | 2.2 | DOE variables and `summary.csv` |
| 7 | MD | 2.3 | Batch command, d3plot / VTK branches, 5 jobs × 2 threads |
| 8 | Code | 2.3 | Completeness check of all 135 runs |
| 9 | MD | 2.4 | Ground truth to VTU for ParaView |
| 10 | Code | 2.4 | Runs `export_vtu.py`, checks counts and fields |
| 11 | MD | 2.4 | 11 cases, one DOE variable at a time |
| 12 | Code | 2.4 | Parameter tables + 3 group GIFs |
| 13 | MD | 2.4 | Combined PVD layout for ParaView |
| 14 | Code | 2.4 | Writes `doe_11cases.pvd` |
| 15 | MD | 2.5 | Rename d3plot, build `global_features.json` |
| 16 | Code | 2.5 | Level counts in `global_features.json` |
| 17 | MD | 2.5 | What Curator reads, wall-node filter |
| 18 | Code | 2.5 | run1 files sorted by who uses them |
| 19 | MD | 3 | ETL command, time step, missing `.k` warning |
| 20 | Code | 3 | run1 from d3plot to VTP, contents |
| 21 | MD | 3.1 | Split 121 / 5 / 9, text sort |
| 22 | Code | 3.1 | Counts and run names per split |
| 23 | MD | 4.1 | Experiment config |
| 24 | Code | 4.1 | Hydra config printout |
| 25 | MD | 4.1 | Datapipe notes |
| 26 | Code | 4.1 | One test sample and its shapes |
| 27 | MD | 4.1 | Model: I/O figure, architecture figure |
| 28 | Code | 4.1 | Loads the checkpoint, 7.2M parameters |
| 29 | MD | 4.1 | Forward hooks explained |
| 30 | Code | 4.1 | Real intermediate tensor shapes |
| 31 | MD | 4.2 | Training command, Windows problems, two runs |
| 32 | Code | 4.2 | Epochs and epoch time from `train.log` |
| 33 | MD | 4.3 | TensorBoard |
| 34 | Code | 4.3 | Training loss and validation MSE |
| 35 | MD | 4.3 | Error per rollout step |
| 36 | Code | 4.3 | Validation MSE per step |
| 37 | MD | 4.3 | Validation image |
| 38 | Code | 4.3 | Renders ground truth / prediction / error image |
| 39 | MD | 4.4–4.5 | Live GIFs, when to stop |
| 40 | MD | 5.1 | Two-model table, inference, export, error definition |
| 41 | Code | 5.1 | Shared helper functions |
| 42 | MD | 5.2 | Position-only model |
| 43 | Code | 5.2 | Export to `predict_disponly/` |
| 44 | MD | 5.2 | — |
| 45 | Code | 5.2 | Error table and bar chart |
| 46 | MD | 5.2 | — |
| 47 | Code | 5.2 | Error over time |
| 48 | MD | 5.2 | Animation layout |
| 49 | Code | 5.2 | 9 test GIFs |
| 50 | MD | 5.3 | Position + stress/strain model |
| 51 | Code | 5.3 | Export to `predict/` |
| 52 | MD | 5.3 | — |
| 53 | Code | 5.3 | Error table and bar chart (disp, eps, stress) |
| 54 | MD | 5.3 | — |
| 55 | Code | 5.3 | Error over time |
| 56 | MD | 5.3 | 3 × 3 animation layout |
| 57 | Code | 5.3 | 9 test GIFs |
| 58 | MD | 5.3 | Per-field MSE |
| 59 | Code | 5.3 | `per_field_mse.py` for run91, run95 |
| 60 | MD | 5.4 | Side by side |
| 61 | Code | 5.4 | Table, bar chart, overlaid curves |
| 62 | MD | 5.4 | Observations |
| 63 | MD | 6.1 | Where stress/strain data comes from |
| 64 | Code | 6.1 | Fields in the last VTK frame |
| 65 | MD | 6.2 | Mapping by `ELEMENT_ID` |
| 66 | Code | 6.2 | 135 / 135 files, max stress matches |
| 67 | MD | 6.3–6.4 | Config, the known problem |
| 68 | Code | 6.4 | MSE of every checkpoint |
| 69 | MD | 6.4 | Interpretation, loss as the cause |
| 70 | MD | 7 | The two models |
| 71 | Code | 7.1 | Error table |
| 72 | MD | 7.2–7.4 | R², scatter plots, GIFs, conclusions |
| 73 | MD | 8 | Related paper, not directly comparable |
| 74 | MD | 9.1–9.3 | Three-model setup, DI-GNN re-implementation |
| 75 | Code | 9.3 | Summary table of the three models |
| 76 | MD | 9.3 | Comparison figures |
| 77 | Code | 9.4 | Test runs: parameters and error per model |
| 78 | MD | 9.4 | Extrapolation, conclusion |
| 79 | MD | Summary | Folder tree, pipeline figure |
