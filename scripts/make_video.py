"""Fabrique une vidéo de convoyeur à partir d'images de test (vue de dessus)."""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--images", default="data/yolo/images/test")
p.add_argument("--out", default="data/demo.webm")
p.add_argument("--count", type=int, default=12)
a = p.parse_args()

files = sorted(Path(a.images).glob("*.png"))
random.Random(3).shuffle(files)
S, gap, speed, fps = 512, 620, 8, 25
tiles = [cv2.resize(cv2.imread(str(f)), (S, S)) for f in files[:a.count]]
W = 900
bg = tiles[0][3, 3].tolist()
strip = np.full((S, W + gap * len(tiles) + W, 3), bg, np.uint8)
for i, t in enumerate(tiles):
    strip[:, W + i * gap:W + i * gap + S] = t
out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"VP80"), fps, (W, S))
for x in range(0, strip.shape[1] - W, speed):
    out.write(strip[:, x:x + W])
out.release()
print(a.out, "créée ; ordre :", [f.stem for f in files[:a.count]])
