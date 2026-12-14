"""Pist köşe tespiti: YOLO11-pose (4 anahtar nokta) eğitimi.

Anahtar noktalar: 0 yakın-sol, 1 yakın-sağ, 2 uzak-sağ, 3 uzak-sol. Yatay çevirmede sol/sağ yer değiştirir
(flip_idx = [1, 0, 3, 2]).
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
VERI = HERE / "data/pist"
BOLUM = {"egitim": range(0, 2400), "dogrulama": range(2400, 2700), "test": range(2700, 3000)}


def yaml_yaz():
    for ad, r in BOLUM.items():
        (VERI / f"{ad}.txt").write_text("".join(f"{(VERI / 'images' / f'pist_{i:06d}.jpg').as_posix()}\n" for i in r))
    y = HERE / "configs/pist.yaml"
    y.parent.mkdir(exist_ok=True)
    y.write_text(f"path: {VERI.as_posix()}\ntrain: egitim.txt\nval: dogrulama.txt\ntest: test.txt\n"
                 "kpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames:\n  0: pist\n")
    return y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s-pose.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    m = YOLO(a.model)
    m.train(data=str(yaml_yaz()), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, workers=a.workers, seed=0,
            project=str(HERE / "runs"), name=a.name, exist_ok=False, close_mosaic=5, mosaic=0.5,
            degrees=0.0, perspective=0.0, patience=1000, plots=True)
