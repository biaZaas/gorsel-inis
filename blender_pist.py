"""Blender (bpy) içinde çalışan sentetik pist yaklaşma görüntüsü üreticisi.

Doğrudan çağrılmaz; `uret.py` Blender'ı arka planda şöyle başlatır:
    blender.exe -b --factory-startup -P blender_pist.py -- --out <klasör> --start 0 --count 100 --seed 0

Koordinat sistemi (pist çerçevesi, metre): eşik (threshold) çizgisinin ortası orijin, pist +Y yönünde uzanır,
+X sağ, +Z yukarı. Pist köşeleri: 0 yakın-sol (-w/2, 0), 1 yakın-sağ (w/2, 0), 2 uzak-sağ (w/2, L), 3 uzak-sol (-w/2, L).

Her görüntü için:
  * rastgele zemin (çim/toprak/beton), pist (genişlik 23–45 m, uzunluk 800–3000 m), eşik çizgileri, orta çizgi,
    kenar çizgileri, nişan noktası işaretleri, paralel taksi yolu ve rastgele yollar (dikkat dağıtıcı)
  * kamera süzülme açısında (2–5°) eşikten 150–2500 m uzakta, yanal sapma ve yönelim gürültüsüyle
  * etiketler: 4 köşenin pikseli (YOLO-pose) + kameranın gerçek pozu ve iç parametreleri (meta JSON)
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

W, H = 1280, 720
LENS_MM, SENSOR_MM = 35.0, 36.0  # sabit kamera: fx = 35/36*1280 ≈ 1244 px, yatay görüş açısı ≈ 54°

GROUND_STYLES = {
    "grass": [(0.05, 0.12, 0.03), (0.15, 0.22, 0.06)],
    "dry_grass": [(0.20, 0.18, 0.08), (0.35, 0.30, 0.14)],
    "concrete": [(0.35, 0.34, 0.32), (0.55, 0.54, 0.5)],
    "dirt": [(0.18, 0.12, 0.07), (0.33, 0.25, 0.16)],
}


def parse_args():
    import argparse
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=16)
    return ap.parse_args(argv)


def setup_render(samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 92
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPTIX"
    except TypeError:
        pass
    sc.render.use_persistent_data = True
    sc.cycles.max_bounces = 3
    for vt in ("AgX", "Filmic", "Standard"):
        try:
            sc.view_settings.view_transform = vt
            break
        except TypeError:
            continue
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            if any(d.type == backend for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == backend
                sc.cycles.device = "GPU"
                break
        except TypeError:
            continue


def new_material(name, color=(0.5, 0.5, 0.5, 1), rough=0.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = color
    b.inputs["Roughness"].default_value = rough
    return m


def noise_material(name, c1, c2, rng, scale=(0.01, 0.08)):
    """Dünya koordinatlı iki ölçekli gürültü dokusu (sentetik-veri projesindeki zemin malzemesinin uyarlaması)."""
    jit = lambda c: tuple(max(0, min(1, x * rng.uniform(0.75, 1.3))) for x in c) + (1,)
    m = new_material(name)
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = rng.uniform(*scale)
    noise.inputs["Detail"].default_value = 10
    noise.inputs["Roughness"].default_value = rng.uniform(0.5, 0.7)
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = rng.uniform(2, 8)
    mix = nt.nodes.new("ShaderNodeMath"); mix.operation = "MULTIPLY_ADD"
    mix.inputs[1].default_value = 0.35
    nt.links.new(geo.outputs["Position"], noise.inputs["Vector"])
    nt.links.new(geo.outputs["Position"], fine.inputs["Vector"])
    nt.links.new(fine.outputs["Fac"], mix.inputs[0])
    nt.links.new(noise.outputs["Fac"], mix.inputs[2])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[0].color = jit(c1)
    ramp.color_ramp.elements[1].color = jit(c2)
    nt.links.new(mix.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    # Alçak bakış açısında Fresnel yansıması gökyüzünü yansıtıp zemini beyazlatır; mat zemin için kısılır.
    for ad in ("Specular IOR Level", "Specular"):
        if ad in bsdf.inputs:
            bsdf.inputs[ad].default_value = 0.05
            break
    return m


def rect(name, cx, cy, sx, sy, mat, z=0.0, rot=0.0):
    """Merkezi (cx, cy), boyutu sx × sy metre olan yatay dikdörtgen."""
    bpy.ops.mesh.primitive_plane_add(size=1, location=(cx, cy, z))
    p = bpy.context.active_object
    p.name = name
    p.scale = (sx, sy, 1)
    p.rotation_euler = (0, 0, rot)
    p.data.materials.append(mat)
    return p


def build_world(rng):
    sc = bpy.context.scene
    world = bpy.data.worlds.new("W"); sc.world = world; world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    sky = world.node_tree.nodes.new("ShaderNodeTexSky")
    world.node_tree.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = rng.uniform(0.08, 0.3)
    sun_d = bpy.data.lights.new("Sun", "SUN")
    sun_d.energy = rng.uniform(1.5, 4.0)
    sc.view_settings.exposure = rng.uniform(-2.6, -1.2)
    sun_d.angle = math.radians(rng.uniform(0.5, 5))
    sun_d.color = (1.0, rng.uniform(0.88, 1.0), rng.uniform(0.75, 1.0))
    sun = bpy.data.objects.new("Sun", sun_d); sc.collection.objects.link(sun)
    elev, az = math.radians(rng.uniform(10, 80)), rng.uniform(0, 2 * math.pi)
    sun.rotation_euler = Euler((math.pi / 2 - elev, 0, az))
    return dict(sun_elev_deg=round(math.degrees(elev), 1))


def build_airport(rng):
    style = rng.choice(list(GROUND_STYLES))
    rect("zemin", 0, 4000, 30000, 30000, noise_material("zemin", *GROUND_STYLES[style], rng), z=-0.05)
    w = rng.uniform(23, 45)
    L = rng.uniform(800, 3000)
    asf = rng.uniform(0.05, 0.16)
    pist_m = noise_material("asfalt", (asf * 0.7,) * 3, (asf * 1.3,) * 3, rng, scale=(0.05, 0.3))
    beyaz = new_material("beyaz", (0.8, 0.8, 0.78, 1), 0.6)
    rect("pist", 0, L / 2, w, L, pist_m)
    # omuz (shoulder): pistten biraz açık/koyu şerit, köşe tespitini zorlaştıran yakın kenarlar
    if rng.random() < 0.5:
        om = rng.uniform(3, 8)
        om_m = noise_material("omuz", (asf * 1.2,) * 3, (asf * 1.8,) * 3, rng)
        for s in (-1, 1):
            rect(f"omuz{s}", s * (w / 2 + om / 2), L / 2, om, L, om_m, z=-0.01)
    z = 0.02
    # kenar çizgileri
    for s in (-1, 1):
        rect(f"kenar{s}", s * (w / 2 - 0.6), L / 2, 0.9, L, beyaz, z)
    # eşik çizgileri (her iki uçta), genişliğe göre şerit sayısı
    n = 8 if w < 30 else (12 if w < 40 else 16)
    aralik = (w - 6) / n
    for uc in (0, 1):
        y = 6 + 15 if uc == 0 else L - 6 - 15
        for k in range(n):
            x = -w / 2 + 3 + aralik * (k + 0.5)
            if abs(x) < 1.5:
                continue
            rect(f"esik{uc}_{k}", x, y, 1.8, 30, beyaz, z)
    # orta çizgi kesikleri
    y = 60.0
    while y < L - 60:
        rect("orta", 0, y + 15, 0.9, 30, beyaz, z)
        y += 50
    # nişan noktası
    if L > 1200:
        for uc in (0, 1):
            yy = 300 + 22 if uc == 0 else L - 300 - 22
            for s in (-1, 1):
                rect(f"nisan{uc}{s}", s * w / 4, yy, min(10, w / 5), 45, beyaz, z)
    # paralel taksi yolu ve bağlantılar (dikkat dağıtıcı)
    if rng.random() < 0.7:
        s = rng.choice((-1, 1))
        tx = s * rng.uniform(120, 250)
        tw = rng.uniform(15, 23)
        rect("taksi", tx, L / 2, tw, L * rng.uniform(0.6, 1.0), pist_m, z=0.0)
        for yy in (rng.uniform(0, L * 0.3), rng.uniform(L * 0.6, L)):
            rect("baglanti", (tx + s * (-w / 2)) / 2, yy, abs(tx) - w / 2, tw, pist_m, z=0.0)
    # rastgele yollar
    for k in range(rng.randint(0, 3)):
        rect(f"yol{k}", rng.uniform(-1500, 1500), rng.uniform(-2500, L + 1000), rng.uniform(6, 12), 8000,
             pist_m, z=-0.02, rot=rng.uniform(0, math.pi))
    return w, L, style


def setup_camera(rng, w, L):
    sc = bpy.context.scene
    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens, cam_d.sensor_width, cam_d.sensor_fit = LENS_MM, SENSOR_MM, "HORIZONTAL"
    cam_d.clip_end = 40000
    cam = bpy.data.objects.new("Cam", cam_d); sc.collection.objects.link(cam); sc.camera = cam
    d = math.exp(rng.uniform(math.log(150), math.log(2500)))   # eşiğe yatay uzaklık, log-düzgün
    gs = math.radians(rng.uniform(2.0, 5.0))                   # süzülme açısı
    aim_y = min(300.0, L * 0.25)                               # temas bölgesi nişan noktası
    h = (d + aim_y) * math.tan(gs)
    x = rng.gauss(0, 0.03 * d)                                 # yanal sapma
    cam.location = (x, -d, h)
    # nişan noktasına bak, sonra yönelim gürültüsü ekle
    yon = Vector((0, aim_y, 0)) - cam.location
    rot = yon.to_track_quat("-Z", "Y").to_euler()
    # Not: matrix_world sahne güncellenmeden okunursa birim matristir; bu yüzden matris açıkça kurulur.
    rot.rotate(Euler((math.radians(rng.uniform(-3, 3)), 0, math.radians(rng.uniform(-4, 4)))))
    roll = Matrix.Rotation(math.radians(rng.uniform(-8, 8)), 4, "Z")
    cam.matrix_world = Matrix.Translation(cam.location) @ rot.to_matrix().to_4x4() @ roll
    return cam, dict(uzaklik_m=d, suzulme_deg=math.degrees(gs), yukseklik_m=h, yanal_m=x)


def K_matris():
    fx = LENS_MM / SENSOR_MM * W
    return [[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]]


def project(cam, P):
    """Dünya noktalarını OpenCV piksel koordinatına izdüşürür. -> (N,2), derinlik"""
    Mw = np.array(cam.matrix_world.inverted(), dtype=float)
    pc = P @ Mw[:3, :3].T + Mw[:3, 3]           # Blender kamera çerçevesi: -Z ileri, +Y yukarı
    pcv = pc * np.array([1, -1, -1])             # OpenCV çerçevesi: +Z ileri, +Y aşağı
    K = np.array(K_matris())
    uv = (pcv @ K.T)
    return uv[:, :2] / uv[:, 2:3], pcv[:, 2]


def main():
    args = parse_args()
    out = Path(args.out).resolve()
    for sub in ("images", "labels", "meta"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(args.start, args.start + args.count)
            if not (out / "images" / f"pist_{i:06d}.jpg").exists()]
    if not todo:
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_render(args.samples)
    for i in todo:
        name = f"pist_{i:06d}"
        rng = random.Random(args.seed * 1_000_003 + i)
        for o in list(bpy.context.scene.collection.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        for wd in list(bpy.data.worlds):
            bpy.data.worlds.remove(wd)
        bpy.data.orphans_purge(do_recursive=True)
        dunya = build_world(rng)
        w, L, style = build_airport(rng)
        cam, cm = setup_camera(rng, w, L)
        bpy.context.view_layer.update()
        kose = np.array([[-w / 2, 0, 0], [w / 2, 0, 0], [w / 2, L, 0], [-w / 2, L, 0]], float)
        uv, z = project(cam, kose)
        gorunur = [(0 <= u < W) and (0 <= v < H) and zz > 0 for (u, v), zz in zip(uv, z)]
        bpy.context.scene.render.filepath = str(out / "images" / f"{name}.jpg")
        bpy.ops.render.render(write_still=True)
        # YOLO-pose: sınıf cx cy w h  x1 y1 v1 ... (normalize); kutu görünen köşelerin kırpılmış zarfı
        u_, v_ = np.clip(uv[:, 0], 0, W - 1), np.clip(uv[:, 1], 0, H - 1)
        bx0, bx1, by0, by1 = u_.min(), u_.max(), v_.min(), v_.max()
        kp = " ".join(f"{(u / W) if g else 0:.6f} {(v / H) if g else 0:.6f} {2 if g else 0}"
                      for (u, v), g in zip(uv, gorunur))
        (out / "labels" / f"{name}.txt").write_text(
            f"0 {(bx0 + bx1) / 2 / W:.6f} {(by0 + by1) / 2 / H:.6f} {max(bx1 - bx0, 2) / W:.6f} "
            f"{max(by1 - by0, 2) / H:.6f} {kp}\n")
        Mw = np.array(cam.matrix_world, dtype=float)
        meta = dict(cm, **dunya, zemin=style, pist_genislik_m=w, pist_uzunluk_m=L, K=K_matris(),
                    kamera_konum=list(Mw[:3, 3]), kamera_R_dunya=Mw[:3, :3].tolist(),
                    kose_uv=uv.astype(float).tolist(), kose_gorunur=[bool(g) for g in gorunur])
        (out / "meta" / f"{name}.json").write_text(json.dumps(meta))
        print(f"[pist] {name}: d={cm['uzaklik_m']:.0f} m, gorunur={sum(gorunur)}", flush=True)


if __name__ == "__main__":
    main()
