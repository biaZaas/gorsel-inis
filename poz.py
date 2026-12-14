"""Pist köşelerinden kamera pozu (PnP) ve hata ölçümü.

Pist çerçevesi = Blender dünya çerçevesi: eşik ortası orijin, pist +Y, +X sağ, +Z yukarı.
Varsayım: pistin genişliği ve uzunluğu bilinir (havalimanı veri tabanından), kamera iç parametreleri bilinir.

Kaynaklar (`--kaynak`):
  gercek       : Blender'ın izdüşürdüğü gerçek köşeler (geometrinin üst sınırı)
  gurultu_<s>  : gerçek köşelere s piksel standart sapmalı Gauss gürültüsü (hassasiyet analizi)
  model        : eğitilmiş YOLO-pose modelinin tahmini (--weights)
Çıktı: results/<ad>/metrics.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
VERI = HERE / "data/pist"
BL2CV = np.diag([1.0, -1.0, -1.0])  # Blender kamera çerçevesi -> OpenCV kamera çerçevesi
ARALIK = [(150, 400), (400, 1000), (1000, 2500)]


def pist_noktalari(w, L):
    return np.array([[-w / 2, 0, 0], [w / 2, 0, 0], [w / 2, L, 0], [-w / 2, L, 0]], np.float64)


def poz_coz(uv, w, L, K):
    """-> (kamera konumu (3,), R_dunya->kamera(cv)) ya da None. IPPE düzlemsel 4 nokta için iki çözüm döndürür;
    kameranın zeminin üstünde (z>0) olduğu ve yeniden izdüşüm hatası en küçük çözüm seçilir."""
    P = pist_noktalari(w, L)
    n, rvecs, tvecs, hatalar = cv2.solvePnPGeneric(P, np.asarray(uv, np.float64), np.asarray(K, np.float64), None,
                                                    flags=cv2.SOLVEPNP_IPPE)
    en = None
    for rv, tv, e in zip(rvecs, tvecs, np.ravel(hatalar)):
        R, _ = cv2.Rodrigues(rv)
        C = (-R.T @ tv).ravel()
        if C[2] > 0 and (en is None or e < en[2]):
            en = (C, R, float(e))
    return en


def konum_yonelim_bilinen(uv, w, L, K, R):
    """Yönelim R (dünya->kamera) biliniyorsa (IMU ya da ufuk kestirimi): her köşe pikseli dünyada bir ışın verir,
    kamera merkezi C tüm ışınlara en yakın nokta olarak doğrusal en küçük karelerle bulunur."""
    P = pist_noktalari(w, L)
    r = (np.linalg.inv(K) @ np.c_[uv, np.ones(len(uv))].T).T @ R  # ışın yönleri dünya çerçevesinde (R^T r)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    A = np.zeros((3, 3)); b = np.zeros(3)
    for p, d in zip(P, r):
        M = np.eye(3) - np.outer(d, d)
        A += M; b += M @ p
    C = np.linalg.solve(A, b)
    return (C, R, float("nan")) if C[2] > 0 else None


def rastgele_donme(sigma_deg, rng):
    v = rng.normal(0, np.radians(sigma_deg), 3)
    return cv2.Rodrigues(v)[0]


def aci_farki_deg(R1, R2):
    c = (np.trace(R1 @ R2.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default="gercek")
    ap.add_argument("--weights")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--bolum", default="test")
    ap.add_argument("--yonelim_gurultu", type=float, default=None,
                    help="verilirse yönelim bilinen kabul edilir (eksen başına bu kadar derece Gauss gürültüsüyle) "
                         "ve konum doğrusal olarak çözülür; verilmezse PnP (IPPE)")
    ap.add_argument("--ad", required=True)
    a = ap.parse_args()
    out = HERE / "results" / a.ad
    if out.exists():
        raise SystemExit(f"{out} zaten var")
    ids = {"test": range(2700, 3000), "dogrulama": range(2400, 2700)}[a.bolum]
    rng = np.random.default_rng(0)
    model = None
    if a.kaynak == "model":
        from ultralytics import YOLO
        model = YOLO(a.weights)
    kayit = []
    for i in ids:
        m = json.loads((VERI / "meta" / f"pist_{i:06d}.json").read_text())
        K, w, L = np.array(m["K"]), m["pist_genislik_m"], m["pist_uzunluk_m"]
        gt_uv = np.array(m["kose_uv"])
        C_gt = np.array(m["kamera_konum"])
        R_gt = BL2CV @ np.array(m["kamera_R_dunya"]).T
        k = {"id": i, "uzaklik_m": m["uzaklik_m"], "tum_kose_gorunur": all(m["kose_gorunur"])}
        t0 = time.perf_counter()
        if a.kaynak == "gercek":
            uv = gt_uv
        elif a.kaynak.startswith("gurultu_"):
            uv = gt_uv + rng.normal(0, float(a.kaynak.split("_")[1]), gt_uv.shape)
        else:
            r = model.predict(str(VERI / "images" / f"pist_{i:06d}.jpg"), imgsz=a.imgsz, conf=0.25, verbose=False)[0]
            if len(r.boxes) == 0:
                uv = None
            else:
                j = int(r.boxes.conf.argmax())
                uv = r.keypoints.xy[j].cpu().numpy().astype(np.float64)
                k["kose_hata_px"] = np.linalg.norm(uv - gt_uv, axis=1).tolist()
        k["sure_s"] = time.perf_counter() - t0
        if uv is None:
            sonuc = None
        elif a.yonelim_gurultu is None:
            sonuc = poz_coz(uv, w, L, K)
        else:
            sonuc = konum_yonelim_bilinen(uv, w, L, K, rastgele_donme(a.yonelim_gurultu, rng) @ R_gt)
        if sonuc is not None:
            C, R, rep = sonuc
            e = C - C_gt
            k.update(tespit=True, hata_m=float(np.linalg.norm(e)), boyuna_m=float(e[1]), yanal_m=float(e[0]),
                     dikey_m=float(e[2]), yonelim_deg=aci_farki_deg(R, R_gt), yeniden_izdusum_px=rep)
        else:
            k["tespit"] = False
        kayit.append(k)

    def ozet(K_):
        ok = [k for k in K_ if k["tespit"]]
        o = {"n": len(K_), "poz_bulunan": len(ok)}
        if ok:
            for ad in ("hata_m", "boyuna_m", "yanal_m", "dikey_m", "yonelim_deg"):
                v = np.abs([k[ad] for k in ok])
                o[ad] = {"medyan": float(np.median(v)), "p90": float(np.percentile(v, 90))}
            # göreli hata: mesafeye oranı (yüzde)
            o["goreli_hata_yuzde_medyan"] = float(np.median([100 * k["hata_m"] / k["uzaklik_m"] for k in ok]))
            kh = [e for k in ok if "kose_hata_px" in k for e in k["kose_hata_px"]]
            if kh:
                o["kose_hata_px"] = {"medyan": float(np.median(kh)), "p90": float(np.percentile(kh, 90))}
        return o

    ozetler = {"tum": ozet(kayit)}
    for lo, hi in ARALIK:
        ozetler[f"{lo}-{hi}m"] = ozet([k for k in kayit if lo <= k["uzaklik_m"] < hi])
    out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps({"ayarlar": vars(a), "ozet": ozetler, "kareler": kayit},
                                                 indent=1, ensure_ascii=False))
    print(json.dumps(ozetler, ensure_ascii=False))


if __name__ == "__main__":
    main()
