"""Images DESSINÉES au format MVTec 'bottle' (vue de dessus) pour tester sans le vrai jeu."""
import random
from pathlib import Path

import cv2
import numpy as np

S = 512


def bottle(rng, kind):
    img = np.full((S, S, 3), rng.randint(225, 245), np.uint8)
    mask = np.zeros((S, S), np.uint8)
    cx, cy = S // 2 + rng.randint(-12, 12), S // 2 + rng.randint(-12, 12)
    R = rng.randint(185, 210)
    for f, col in ((1, (20, 30, 45)), (.82, (35, 60, 95)), (.62, (15, 25, 40)),
                   (.40, (45, 75, 115)), (.22, (25, 45, 70))):
        cv2.circle(img, (cx, cy), int(R * f), col, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (int(R * .9),) * 2, rng.randint(0, 360), 0, 60, (110, 150, 185), 4)
    ang = rng.uniform(0, 6.283)
    if kind.startswith("broken"):
        big = kind == "broken_large"
        half = rng.uniform(.3, .55) if big else rng.uniform(.06, .11)
        depth = rng.uniform(.62, .72) if big else rng.uniform(.85, .9)
        pts = [(cx + R * r * np.cos(ang + d), cy + R * r * np.sin(ang + d))
               for r, d in ((1.02, -half), (depth, -half * .4), (depth + .08, 0),
                            (depth, half * .5), (1.02, half), (1.02, 0))]
        cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
        ring = np.zeros_like(mask)
        cv2.circle(ring, (cx, cy), R, 255, -1)
        mask &= ring
        img[mask > 0] = (170, 200, 215)
    elif kind == "contamination":
        r = R * rng.uniform(0, .55)
        x, y = int(cx + r * np.cos(ang)), int(cy + r * np.sin(ang))
        for _ in range(rng.randint(3, 6)):
            c = (x + rng.randint(-18, 18), y + rng.randint(-18, 18))
            axes = (rng.randint(8, 20), rng.randint(5, 14))
            cv2.ellipse(mask, c, axes, rng.randint(0, 180), 0, 360, 255, -1)
        img[mask > 0] = rng.choice([(200, 210, 190), (60, 160, 90), (210, 210, 210)])
    noise = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8), mask


def main():
    rng = random.Random(1)
    root = Path("data/synthetique/bottle")
    plan = [("train", "good", 80), ("test", "good", 20), ("test", "broken_large", 40),
            ("test", "broken_small", 40), ("test", "contamination", 40)]
    for part, kind, n in plan:
        d = root / part / kind
        d.mkdir(parents=True, exist_ok=True)
        g = root / "ground_truth" / kind
        for i in range(n):
            img, mask = bottle(rng, kind)
            cv2.imwrite(str(d / f"{i:03d}.png"), img)
            if kind != "good":
                g.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(g / f"{i:03d}_mask.png"), mask)
    print("Images dessinées créées dans", root)


if __name__ == "__main__":
    main()
