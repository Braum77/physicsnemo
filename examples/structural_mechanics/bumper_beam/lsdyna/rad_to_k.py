"""Convert the OpenRadioss starter deck into an LS-DYNA keyword file for LS-PrePost.

    python lsdyna/rad_to_k.py [input.rad] [output.k]

Converted (geometry + model setup):
    /NODE                    -> *NODE
    /SHELL, /SH3N            -> *ELEMENT_SHELL (triangles repeat n3 as n4)
    /PART, /PROP/SHELL       -> *PART, *SECTION_SHELL (thickness, NIP)
    /MAT/PLAS_JOHNS          -> *MAT_SIMPLIFIED_JOHNSON_COOK (a, b, n, c)
    /SPRING (spot welds)     -> *ELEMENT_BEAM (ELFORM 9) + *MAT_SPOTWELD + *CONTACT_SPOTWELD
    /RBODY + /BCS            -> *CONSTRAINED_NODAL_RIGID_BODY_SPC_INERTIA
    /RWALL/CYL               -> *RIGIDWALL_GEOMETRIC_CYLINDER
    /INIVEL                  -> *INITIAL_VELOCITY
    /GRAV                    -> *LOAD_BODY_Z
    /INTER/TYPE7             -> *CONTACT_AUTOMATIC_SINGLE_SURFACE

Not converted or approximated (see printed notes): /FAIL/BIQUAD, /PROP/SPR_BEAM stiffness
curves, rigid-wall friction, /TH, /ACCEL, /SECT.
"""
import os
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IN = os.path.join(HERE, "..", "dataset_generation", "templates", "Bumper_Beam_AP_meshed_0000.rad")
DEFAULT_OUT = os.path.join(HERE, "Bumper_Beam_AP_meshed.k")

SPOTWELD_SEC, SPOTWELD_MAT = 100, 100
SPOTWELD_DIAMETER = 6.0  # mm, not in the Radioss deck (springs have no diameter)
RBODY_NSET, SPOTWELD_PSET, SHELL_PSET, GRAV_CURVE = 1, 1, 2, 1


def read_blocks(path):
    """Return a list of (keyword_parts, data_lines); comment and blank lines are dropped."""
    blocks = []
    with open(path) as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if ln.startswith("/"):
                blocks.append((ln.strip().split("/")[1:], []))
            elif blocks and ln.strip() and not ln.startswith("#"):
                blocks[-1][1].append(ln)
    return blocks


def f10(x):
    """Format a number into a 10-char field."""
    if isinstance(x, float) and abs(x) < 1e-9:
        x = 0.0
    if isinstance(x, int):
        return f"{x:>10d}"
    for p in (8, 7, 6, 5, 4, 3):
        s = f"{x:.{p}g}"
        if len(s) <= 10:
            return f"{s:>10}"
    raise ValueError(x)


def card(*vals):
    return "".join(" " * 10 if v is None else f10(v) for v in vals)


def parse(path):
    m = {"nodes": OrderedDict(), "parts": OrderedDict(), "shells": [], "springs": [],
         "mats": {}, "props": {}, "grnod": {}}
    for kw, data in read_blocks(path):
        key = kw[0]
        sub = kw[1] if len(kw) > 1 else ""
        if key == "NODE":
            for ln in data:
                t = ln.split()
                m["nodes"][int(t[0])] = tuple(float(v) for v in t[1:4])
        elif key == "PART":
            t = data[1].split()
            m["parts"][int(sub)] = {"name": data[0].strip(), "prop": int(t[0]), "mat": int(t[1])}
        elif key in ("SHELL", "SH3N"):
            n = 4 if key == "SHELL" else 3
            for ln in data:
                t = [int(v) for v in ln.split()]
                m["shells"].append((t[0], int(sub), t[1:1 + n]))
        elif key == "SPRING":
            for ln in data:
                t = [int(v) for v in ln.split()]
                m["springs"].append((t[0], int(sub), t[1], t[2]))
        elif key == "MAT" and sub == "PLAS_JOHNS":
            rho = float(data[1].split()[0])
            e, nu = (float(v) for v in data[2].split()[:2])
            a, b, n = (float(v) for v in data[3].split()[:3])
            c = float(data[4].split()[0])
            m["mats"][int(kw[2])] = {"name": data[0].strip(), "rho": rho, "E": e, "nu": nu,
                                     "a": a, "b": b, "n": n, "c": c}
        elif key == "PROP" and sub == "SHELL":
            t = data[3].split()
            m["props"][int(kw[2])] = {"name": data[0].strip(), "nip": int(t[0]), "thick": float(t[2])}
        elif key == "GRNOD" and sub == "NODE":
            m["grnod"][int(kw[2])] = [int(v) for ln in data[1:] for v in ln.split()]
        elif key == "RBODY":
            t = data[1].split()
            m["rbody"] = {"name": data[0].strip(), "main": int(t[0]), "mass": float(t[4]),
                          "grnod": int(t[5]), "J": [float(v) for v in data[2].split()[:3]]}
        elif key == "BCS":
            tra, rot, _, grnod = data[1].split()
            m["bcs"] = {"tra": tra, "rot": rot, "grnod": int(grnod)}
        elif key == "RWALL" and sub == "CYL":
            d = data[2].split()
            m["rwall"] = {"fric": float(d[1]), "diameter": float(d[2]),
                          "M": [float(v) for v in data[3].split()[:3]],
                          "M1": [float(v) for v in data[4].split()[:3]]}
        elif key == "INIVEL":
            m["inivel"] = [float(v) for v in data[1].split()[:3]]
        elif key == "GRAV":
            t = data[1].split()
            m["grav"] = {"funct": int(t[0]), "dir": t[1], "scale": float(t[-1])}
        elif key == "FUNCT":
            m.setdefault("funct", {})[int(sub)] = [tuple(float(v) for v in ln.split()[:2]) for ln in data[1:]]
        elif key == "INTER" and sub == "TYPE7":
            m["contact_fric"] = float(data[4].split()[1])
    return m


def write_k(m, src_path, out_path):
    notes = []
    shell_parts = [pid for pid, p in m["parts"].items() if p["mat"] != 0]
    weld_parts = [pid for pid, p in m["parts"].items() if p["mat"] == 0]
    L = ["*KEYWORD",
         "$ Converted from " + os.path.basename(src_path) + " by lsdyna/rad_to_k.py",
         "$ Original model: Copyright (C) 2022 Altair Engineering Inc., licensed under CC BY-NC 4.0",
         "$ (https://creativecommons.org/licenses/by-nc/4.0/legalcode). Changes: format conversion",
         "$ Radioss -> LS-DYNA, with the approximations listed in rad_to_k.py.",
         "$ Units: kg, mm, ms (stress in GPa)",
         "*TITLE", "Bumper_Beam_AP_meshed (converted from OpenRadioss)"]

    # ---------------- control / output ----------------
    L += ["*CONTROL_TERMINATION", card(100.0),
          "*CONTROL_TIMESTEP", card(0.0, 0.9),
          "*DATABASE_BINARY_D3PLOT", card(2.0)]

    # ---------------- materials ----------------
    for mid, mt in m["mats"].items():
        L += ["*MAT_SIMPLIFIED_JOHNSON_COOK_TITLE", mt["name"],
              card(mid, mt["rho"], mt["E"], mt["nu"]),
              card(mt["a"], mt["b"], mt["n"], mt["c"], None, None, None, 1.0)]
    notes.append("/FAIL/BIQUAD not converted (no failure in the .k)")
    rho, e, nu = m["mats"][1]["rho"], m["mats"][1]["E"], m["mats"][1]["nu"]
    L += ["*MAT_SPOTWELD_TITLE", "spotweld_no_rupture",
          card(SPOTWELD_MAT, rho, e, nu, m["mats"][1]["a"]),
          card(0.0)]
    notes.append(f"spot welds: /PROP/SPR_BEAM springs replaced by MAT_SPOTWELD beams, "
                 f"diameter {SPOTWELD_DIAMETER} mm assumed")

    # ---------------- sections ----------------
    for sid, pr in m["props"].items():
        L += ["*SECTION_SHELL_TITLE", pr["name"],
              card(sid, 2, None, pr["nip"]),
              card(pr["thick"], pr["thick"], pr["thick"], pr["thick"])]
    notes.append("Radioss Ishell=24 (QEPH) mapped to LS-DYNA ELFORM=2 (Belytschko-Tsay)")
    L += ["*SECTION_BEAM_TITLE", "spotweld",
          card(SPOTWELD_SEC, 9, None, None, 1),
          card(SPOTWELD_DIAMETER, SPOTWELD_DIAMETER)]

    # ---------------- parts ----------------
    for pid in shell_parts:
        p = m["parts"][pid]
        L += ["*PART", p["name"], card(pid, p["prop"], p["mat"])]
    for pid in weld_parts:
        L += ["*PART", m["parts"][pid]["name"], card(pid, SPOTWELD_SEC, SPOTWELD_MAT)]

    # ---------------- nodes and elements ----------------
    L.append("*NODE")
    for nid, (x, y, z) in m["nodes"].items():
        L.append(f"{nid:>8d}{x:>16.9g}{y:>16.9g}{z:>16.9g}{0:>8d}{0:>8d}")

    # shell and triangle IDs share one namespace in LS-DYNA; renumber on collision
    seen, next_id = set(), max(e[0] for e in m["shells"]) + 1
    L.append("*ELEMENT_SHELL")
    for eid, pid, conn in m["shells"]:
        if eid in seen:
            eid, next_id = next_id, next_id + 1
        seen.add(eid)
        n = conn + [conn[2]] if len(conn) == 3 else conn
        L.append(f"{eid:>8d}{pid:>8d}" + "".join(f"{v:>8d}" for v in n))
    L.append("*ELEMENT_BEAM")
    for eid, pid, n1, n2 in m["springs"]:
        L.append(f"{eid:>8d}{pid:>8d}{n1:>8d}{n2:>8d}{0:>8d}")

    # ---------------- sets ----------------
    def part_set(sid, pids):
        out = ["*SET_PART_LIST", card(sid)]
        for i in range(0, len(pids), 8):
            out.append(card(*pids[i:i + 8]))
        return out

    L += part_set(SPOTWELD_PSET, weld_parts) + part_set(SHELL_PSET, shell_parts)

    # ---------------- spot weld tie (Radioss /INTER/TYPE2) ----------------
    L += ["*CONTACT_SPOTWELD", card(SPOTWELD_PSET, SHELL_PSET, 2, 2), card(0.0), card(1.0)]

    # ---------------- all-vs-all contact (Radioss /INTER/TYPE7) ----------------
    L += ["*CONTACT_AUTOMATIC_SINGLE_SURFACE", card(SHELL_PSET, 0, 2),
          card(m.get("contact_fric", 0.0), m.get("contact_fric", 0.0)), card(1.0)]

    # ---------------- vehicle mass: rigid body + BCS on its main node ----------------
    rb = m["rbody"]
    main = rb["main"]
    rb_nodes = [main] + [n for n in m["grnod"][rb["grnod"]] if n != main]
    L += ["*SET_NODE_LIST_TITLE", rb["name"], card(RBODY_NSET)]
    for i in range(0, len(rb_nodes), 8):
        L.append(card(*rb_nodes[i:i + 8]))
    # LS-DYNA SPC codes: 1=x 2=y 3=z 4=xy 5=yz 6=zx 7=xyz
    bcs = m["bcs"]
    assert bcs["grnod"] in m["grnod"] and m["grnod"][bcs["grnod"]] == [main], "BCS is not on the RBODY main node"
    fixed = {i for i, f in enumerate(bcs["tra"]) if f == "1"}
    con1 = {frozenset(): 0, frozenset({0}): 1, frozenset({1}): 2, frozenset({2}): 3,
            frozenset({0, 1}): 4, frozenset({1, 2}): 5, frozenset({0, 2}): 6,
            frozenset({0, 1, 2}): 7}[frozenset(fixed)]
    con2 = 7 if bcs["rot"] == "111" else 0
    xc, yc, zc = m["nodes"][main]
    jxx, jyy, jzz = rb["J"]
    vx, vy, vz = m["inivel"]
    L += ["*CONSTRAINED_NODAL_RIGID_BODY_SPC_INERTIA",
          card(1, 0, RBODY_NSET, main),
          card(1, con1, con2),
          card(xc, yc, zc, rb["mass"], 0, main),
          card(jxx, 0.0, 0.0, jyy, 0.0, jzz),
          card(vx, vy, vz, 0.0, 0.0, 0.0)]
    notes.append("/RBODY products of inertia (Jxy=Jyz=Jxz=50) set to 0: the Radioss tensor is singular")

    # ---------------- initial velocity (all nodes, as in /INIVEL on all shell parts + main node) ----
    L += ["*INITIAL_VELOCITY", card(0), card(vx, vy, vz)]

    # ---------------- gravity ----------------
    if "grav" in m:
        g = m["grav"]
        pts = m["funct"][g["funct"]]
        # Radioss: acceleration = scale * f(t), here -0.00981 in Z.
        # LS-DYNA *LOAD_BODY: a positive value pulls in the negative direction.
        L += ["*DEFINE_CURVE_TITLE", "gravity", card(GRAV_CURVE)]
        L += [f"{t:>20.9g}{-g['scale'] * a:>20.9g}" for t, a in pts]
        L += [f"*LOAD_BODY_{g['dir']}", card(GRAV_CURVE, 1.0)]

    # ---------------- pole ----------------
    rw = m["rwall"]
    L += ["*RIGIDWALL_GEOMETRIC_CYLINDER_ID", card(1) + "pole",
          card(0),
          card(*rw["M"], *rw["M1"], 0),
          card(rw["diameter"] / 2, 0.0)]
    notes.append(f"rigid wall friction {rw['fric']} not converted "
                 "(*RIGIDWALL_GEOMETRIC only has frictionless or stick)")
    notes.append("/TH, /ACCEL, /SECT not converted")

    L.append("*END")
    with open(out_path, "w", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    return notes


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IN
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    m = parse(src)
    notes = write_k(m, src, out)
    n_shell = len(m["shells"])
    print(f"{len(m['nodes'])} nodes, {n_shell} shells, {len(m['springs'])} spot welds, "
          f"{len(m['parts'])} parts, {len(m['mats'])} materials -> {out}")
    for n in notes:
        print("  note:", n)


if __name__ == "__main__":
    main()
