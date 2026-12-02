# DoE Deck Modification: `modify_radioss_file()`

This page walks through how [`generate_dataset.py`](dataset_generation/generate_dataset.py) turns the starter deck `_0000.rad` into one deck per DoE run. It is a companion to [INPUT_DECKS.md](INPUT_DECKS.md) (what the decks contain) and [BUMPER_BEAM_REPRODUCTION.md](BUMPER_BEAM_REPRODUCTION.md#22-generate-the-doe-parameter-combinations) (Part 2.2, how to run it).

[`modify_radioss_file()`](dataset_generation/generate_dataset.py#L44-L211) streams the deck line by line as a small state machine. The snippets below are trimmed; click the headings to jump to the full code.

---

## Switching state on each keyword ([L80-L103](dataset_generation/generate_dataset.py#L80-L103))

```python
if sline.startswith("/"):                 # new keyword: reset every state flag and counter
    processing_nodes = processing_prop = processing_inivel = processing_rwall = False
    prop_line_count = inivel_line_count = rwall_data_line_count = 0
    if   sline.upper().startswith("/NODE"):       processing_nodes  = True
    elif sline.upper().startswith("/PROP/SHELL"): processing_prop   = True
    elif sline.upper().startswith("/INIVEL"):     processing_inivel = True
    elif sline.upper().startswith("/RWALL"):      processing_rwall  = True
    f_out.write(line)                     # the keyword line itself is copied as is
    continue

if not sline or sline.startswith("#"):    # blank and comment lines are copied and NOT counted
    f_out.write(line)
    continue
```

Because comment lines are skipped before any counter is incremented, "line N" below means the N-th **data** line of the block, and the title line (e.g. `Prop_DP600`) counts as data line 1.

## `/NODE`: scale every coordinate ([L148-L167](dataset_generation/generate_dataset.py#L148-L167))

```python
elif processing_nodes:
    if len(tokens) == 4:                  # node_id  x  y  z
        nid = tokens[0]
        nx = float(tokens[1]) * sx
        ny = float(tokens[2]) * sy
        nz = float(tokens[3]) * sz
        # re-pad to the fixed-width format: 10 chars for the ID, 20 per coordinate
        f_out.write(f"{nid:>10}{nx:>20.12g}{ny:>20.12g}{nz:>20.12g}\n")
```

## `/PROP/SHELL`: data line 4, field 3 = `Thick` ([L169-L191](dataset_generation/generate_dataset.py#L169-L191))

Deck ([L27840](dataset_generation/templates/Bumper_Beam_AP_meshed_0000.rad#L27840)):

```
/PROP/SHELL/1
Prop_DP600                                   <- data line 1 (title)
#   Ishell    Ismstr     Ish3n    Idrill     (comment, not counted)
        24         0         0         0     <- data line 2
#  hm  hf  hr  dm  dn                        (comment)
         0   0   0   0   0                   <- data line 3
#        N   Istrain               Thick ... (comment)
         5         0                 2.2 ... <- data line 4, tokens[2] = 2.2
```

```python
elif processing_prop:
    prop_line_count += 1
    if prop_line_count == 4:
        old_thick = float(tokens[2])                 # 2.2 mm (DP600) or 1.8 mm (DP1000)
        tokens[2] = f"{old_thick * thick_scale:.4f}"
        # Thick is a 20-char field, the others are 10-char fields
        f_out.write("".join(f"{t:>20}" if i == 2 else f"{t:>10}"
                            for i, t in enumerate(tokens)) + "\n")
```

The counter is reset at every `/PROP/SHELL/n`, so all four shell properties (IDs 1, 2, 6, 7) are scaled.

## `/INIVEL`: data line 2, fields 1-3 = `Vx Vy Vz` ([L193-L208](dataset_generation/generate_dataset.py#L193-L208))

Deck ([L28294](dataset_generation/templates/Bumper_Beam_AP_meshed_0000.rad#L28294)):

```
/INIVEL/TRA/1
Initial_Velocity                             <- data line 1
#   Vx    Vy    Vz   Gnod_id   Skew_id
    -5     0     0        26         0       <- data line 2
```

```python
elif processing_inivel and velocity_vector:
    inivel_line_count += 1
    if inivel_line_count == 2:
        vx, vy, vz = velocity_vector
        out_tokens = [f"{vx:>20.12g}", f"{vy:>20.12g}", f"{vz:>20.12g}"]
        for t in tokens[3:]:              # keep Gnod_id and Skew_id unchanged
            out_tokens.append(f"{t:>10}")
        f_out.write("".join(out_tokens) + "\n")
```

## `/RWALL`: data line 3 = diameter, lines 4-5 shifted together ([L105-L146](dataset_generation/generate_dataset.py#L105-L146))

Deck ([L28504](dataset_generation/templates/Bumper_Beam_AP_meshed_0000.rad#L28504)):

```
/RWALL/CYL/1
RWALL                                        <- data line 1
     2    0    0                             <- data line 2 (node_ID, Slide, ...)
   200   .2   254   0   0                    <- data line 3, tokens[2] = Diameter
  -170    0     0                            <- data line 4 = point M on the cylinder axis
  -170    0     1                            <- data line 5 = second axis point M1
```

```python
if rwall_data_line_count == 3 and "diameter" in rwall_updates:
    tokens[2] = f"{rwall_updates['diameter']:>20.12g}"

elif rwall_data_line_count == 4 and "origin" in rwall_updates:
    old_x, old_y, old_z = map(float, tokens[:3])
    new_x, new_y, new_z = rwall_updates["origin"]
    rwall_shift = [new_x - old_x, new_y - old_y, new_z - old_z]   # remember the offset
    f_out.write(f"{new_x:>20.12g}{new_y:>20.12g}{new_z:>20.12g}\n")

elif rwall_data_line_count == 5 and "origin" in rwall_updates:
    # move M1 by the same offset so the axis keeps its direction (+Z)
    nx, ny, nz = (float(tokens[k]) + rwall_shift[k] for k in range(3))
    f_out.write(f"{nx:>20.12g}{ny:>20.12g}{nz:>20.12g}\n")
```

The cylinder axis is defined by M and M1. Moving only M would tilt the pole, so M1 is shifted by the same offset.

## Everything else ([L210-L211](dataset_generation/generate_dataset.py#L210-L211))

```python
else:
    f_out.write(line)                     # materials, contact, spot welds, /RBODY: copied unchanged
```

## Building the runs ([L248-L282](dataset_generation/generate_dataset.py#L248-L282))

```python
# full factorial over the five DoE parameter lists
combinations = list(itertools.product(geo_range, vel_range, thick_range, dia_range, origin_range))

for i, (geo, vel, thick, dia, origin) in enumerate(combinations, 1):
    out_file = os.path.join(output_root, f"run{i}", os.path.basename(base_file))
    modify_radioss_file(input_path=base_file, output_path=out_file,
                        geo_scales=geo, thick_scale=thick,
                        velocity_vector=vel, rwall_updates=rwall_cfg)  # rwall_cfg skips None values
    shutil.copy(engine_file, run_dir)     # the engine deck _0001.rad is copied unchanged
```

To run it and see the default parameter values, go to [Part 2.2 of the reproduction guide](BUMPER_BEAM_REPRODUCTION.md#22-generate-the-doe-parameter-combinations).
