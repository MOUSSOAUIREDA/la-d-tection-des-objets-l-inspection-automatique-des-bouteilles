"""Évalue la décision défectueux / conforme sur les images jamais vues."""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from inspector import Inspector  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="models/defauts.pt")
p.add_argument("--images", default="data/yolo/images/test")
p.add_argument("--threshold", type=float, default=0.25)
p.add_argument("--imgsz", type=int, default=640)
a = p.parse_args()

ins = Inspector(a.model, imgsz=a.imgsz)
tp = fn = tn = fp = type_ok = 0
for f in sorted(Path(a.images).glob("*.png")):
    truth = "good" if f.name.startswith("good") else f.stem.rsplit("_", 1)[0]
    r = ins.analyze(cv2.imread(str(f)), a.threshold, render=False)
    bad = r["status"] == "defective"
    if truth == "good":
        fp += bad
        tn += not bad
    else:
        tp += bad
        fn += not bad
        type_ok += r["defect_type"] == truth
    if (truth == "good") == bad:
        print(f"ERREUR {f.name} : {r['status']} {r['anomaly_score']}")
print(f"Défauts détectés       : {tp}/{tp + fn}")
print(f"Type de défaut correct : {type_ok}/{tp + fn}")
print(f"Fausses alarmes        : {fp}/{fp + tn}")
