"""Capraz kontrol: her parca, Bambu projesindeki ayarlarin PrusaSlicer karsiligiyla gercekten dilimlenir -> sure, gram, uyari.
(Bambu Studio'nun kendi tahmini degildir; A1'in hiz ve ivme sinirlariyla hesaplanmis yaklasik degerdir.)"""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import bambu as B

W = os.path.join(B.ROOT, "_work", "dilim")
os.makedirs(W, exist_ok=True)
ORTAK = """nozzle_diameter = 0.4
filament_diameter = 1.75
bed_shape = 0x0,256x0,256x256,0x256
max_print_height = 256
gcode_flavor = marlin2
use_relative_e_distances = 1
machine_limits_usage = time_estimate_only
machine_max_acceleration_x = 12000,12000
machine_max_acceleration_y = 12000,12000
machine_max_acceleration_z = 1500,1500
machine_max_acceleration_e = 5000,5000
machine_max_acceleration_extruding = 12000,12000
machine_max_acceleration_retracting = 5000,5000
machine_max_acceleration_travel = 9000,9000
machine_max_feedrate_x = 500,200
machine_max_feedrate_y = 500,200
machine_max_feedrate_z = 30,30
machine_max_feedrate_e = 30,30
machine_max_jerk_x = 9,9
machine_max_jerk_y = 9,9
machine_max_jerk_z = 3,3
machine_max_jerk_e = 3,3
retract_length = 0.8
retract_speed = 30
retract_lift = 0.4
first_layer_height = 0.2
first_layer_extrusion_width = 0.5
external_perimeter_extrusion_width = 0.42
perimeter_extrusion_width = 0.45
infill_extrusion_width = 0.45
solid_infill_extrusion_width = 0.42
top_infill_extrusion_width = 0.42
extrusion_width = 0.42
support_material_extrusion_width = 0.42
fill_pattern = gyroid
top_fill_pattern = monotoniclines
bottom_fill_pattern = monotonic
perimeter_generator = classic
thin_walls = 0
skirts = 0
cooling = 1
fan_always_on = 1
support_material_style = organic
support_material_interface_layers = 2
support_material_threshold = 35
elefant_foot_compensation = 0.12
gcode_resolution = 0.012
layer_gcode = G92 E0
"""
MZ = {
    "pla": """layer_height = 0.12
perimeters = 3
top_solid_layers = 6
bottom_solid_layers = 5
fill_density = 20%
external_perimeter_speed = 45
perimeter_speed = 110
small_perimeter_speed = 40%
infill_speed = 180
solid_infill_speed = 180
top_solid_infill_speed = 150
gap_fill_speed = 200
bridge_speed = 25
support_material_speed = 150
support_material_interface_speed = 80
travel_speed = 500
first_layer_speed = 50
default_acceleration = 3000
external_perimeter_acceleration = 1500
top_solid_infill_acceleration = 2000
first_layer_acceleration = 500
travel_acceleration = 6000
filament_density = 1.25
extrusion_multiplier = 0.98
temperature = 220
first_layer_temperature = 220
bed_temperature = 65
first_layer_bed_temperature = 65
filament_max_volumetric_speed = 21
slowdown_below_layer_time = 10
min_print_speed = 20
support_material_contact_distance = 0.16
support_material_bottom_contact_distance = 0.16
""",
    "tpu": """layer_height = 0.16
perimeters = 3
top_solid_layers = 5
bottom_solid_layers = 4
fill_density = 20%
external_perimeter_speed = 30
perimeter_speed = 40
infill_speed = 45
solid_infill_speed = 40
top_solid_infill_speed = 30
gap_fill_speed = 30
bridge_speed = 25
travel_speed = 300
first_layer_speed = 20
default_acceleration = 2000
external_perimeter_acceleration = 1000
travel_acceleration = 4000
filament_density = 1.22
extrusion_multiplier = 1
temperature = 230
first_layer_temperature = 230
bed_temperature = 45
first_layer_bed_temperature = 45
filament_max_volumetric_speed = 3.6
slowdown_below_layer_time = 8
min_print_speed = 10
""",
    "petg": """layer_height = 0.16
perimeters = 4
top_solid_layers = 5
bottom_solid_layers = 4
fill_density = 25%
external_perimeter_speed = 50
perimeter_speed = 90
infill_speed = 150
solid_infill_speed = 150
top_solid_infill_speed = 100
gap_fill_speed = 100
bridge_speed = 25
support_material_speed = 120
travel_speed = 500
first_layer_speed = 40
default_acceleration = 3000
external_perimeter_acceleration = 1500
travel_acceleration = 6000
filament_density = 1.25
extrusion_multiplier = 0.94
temperature = 245
first_layer_temperature = 245
bed_temperature = 70
first_layer_bed_temperature = 70
filament_max_volumetric_speed = 13
slowdown_below_layer_time = 12
min_print_speed = 10
support_material_contact_distance = 0.2
""",
}


def sn(t):
    r = 0
    for v, u in re.findall(r"(\d+)([dhms])", t):
        r += int(v) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[u]
    return r


def dilim(a):
    mz, n = a
    o = B.PARCA.get(n, {})
    ini = ORTAK + MZ[mz]
    ad = mz + "_" + n.replace("/", "_")
    e = [f"brim_width = {o.get('brim', 0)}", "brim_type = outer_only", f"support_material = {int(bool(o.get('destek')))}", f"support_material_auto = {int(bool(o.get('destek')))}",
         f"support_material_buildplate_only = {int(bool(o.get('tabla')))}", f"seam_position = {'rear' if 'gizli' in o else 'aligned'}"]
    if o.get("yavas"):
        for k_, v_ in (("external_perimeter_speed", 40), ("perimeter_speed", 60), ("infill_speed", 80), ("solid_infill_speed", 80)):
            ini = re.sub(rf"(?m)^{k_} = \d+", f"{k_} = {v_}", ini)
    if o.get("duvar"):
        ini = re.sub(r"perimeters = \d+", f"perimeters = {o['duvar']}", ini)
    if o.get("dolgu"):
        ini = re.sub(r"fill_density = \d+%", f"fill_density = {o['dolgu']}%", ini)
        if o["dolgu"] == 100:
            ini = ini.replace("fill_pattern = gyroid", "fill_pattern = rectilinear")
    c = os.path.join(W, ad + ".ini")
    open(c, "w").write(ini + "\n".join(e) + "\n")
    g = os.path.join(W, ad + ".gcode")
    d = B.donme(n) or 0.0
    p = subprocess.run(["prusa-slicer", "--export-gcode", "--load", c, "--center", "128,128", "--rotate", f"{d:.1f}", "-o", g, os.path.join(B.STL, n + ".stl")], capture_output=True, text=True, timeout=1500)
    out = (p.stdout + p.stderr)
    r = {"malzeme": mz, "dosya": n, "uyari": [l.strip() for l in out.splitlines() if re.search(r"warn|error|empty|float|unsupport|stab|loose", l, re.I) and "EGL" not in l and "Gtk" not in l][:6]}
    if not os.path.exists(g):
        r["hata"] = out[-400:]
        return r
    t = open(g, errors="ignore").read()
    m = re.search(r"estimated printing time \(normal mode\) = (.*)", t)
    w = re.search(r"total filament used \[g\] = ([\d.]+)", t) or re.search(r"filament used \[g\] = ([\d.]+)", t)
    r["sn"], r["g"] = sn(m.group(1)) if m else None, float(w.group(1)) if w else None
    r["destek_g_var"] = ";TYPE:Support material" in t
    xs = [float(v) for v in re.findall(r"^G1 X([\d.-]+) Y[\d.-]+ E", t, re.M)]
    r["x"] = [min(xs), max(xs)] if xs else None
    os.remove(g)
    return r


if __name__ == "__main__":
    L = []
    for ad, (mz, T) in B.PROJE.items():
        for _, q in T:
            for n, _k in q:
                if (mz, n) not in L:
                    L.append((mz, n))
    with ThreadPoolExecutor(2) as ex:
        R = []
        for r in ex.map(dilim, L):
            R.append(r)
            print(r["malzeme"], r["dosya"], (f"{r['sn']/60:.0f} dk {r['g']:.1f} g" if r.get("sn") else r.get("hata", "?")[-200:]), "destek" if r.get("destek_g_var") else "", r["uyari"], flush=True)
    D = {f"{r['malzeme']}|{r['dosya']}": r for r in R}
    json.dump(D, open(os.path.join(B.ROOT, "_work", "dilim.json"), "w"), indent=1, ensure_ascii=False)
    for ad, (mz, T) in B.PROJE.items():
        for isim, q in T:
            s = sum(D[f"{mz}|{n}"]["sn"] * k for n, k in q)
            g = sum(D[f"{mz}|{n}"]["g"] * k for n, k in q)
            print(f"{ad:24s} {isim:48s} {s/3600:5.1f} sa {g:6.0f} g")
