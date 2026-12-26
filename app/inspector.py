"""Analyse d'une image : statut, score, type, masque, image annotée et explication."""
import base64
import threading

import cv2
import numpy as np
from ultralytics import YOLO

INFO = {
    "broken_large": ("Grande cassure", (40, 40, 230),
                     "Une partie importante du verre manque ou est fracturée.",
                     "Éjecter la bouteille et vérifier le convoyeur : risque d'éclats de verre."),
    "broken_small": ("Petite cassure", (0, 140, 255),
                     "Un petit éclat ou une ébréchure est visible sur le verre.",
                     "Éjecter la bouteille : l'ébréchure peut couper ou nuire à l'étanchéité."),
    "contamination": ("Contamination", (200, 0, 200),
                      "Un corps étranger ou une salissure est visible.",
                      "Éjecter la bouteille et contrôler le lavage et la propreté de la ligne."),
    # classes du jeu Roboflow "product defect detection"
    "crumbled": ("Bouteille écrasée", (40, 40, 230),
                 "La bouteille est froissée ou déformée.",
                 "Éjecter la bouteille et vérifier le convoyeur et la remplisseuse."),
    "no-cap": ("Bouchon absent", (0, 140, 255),
               "Le goulot est visible sans bouchon.",
               "Éjecter la bouteille et contrôler la boucheuse."),
    "no-label": ("Étiquette absente", (200, 0, 200),
                 "Aucune étiquette n'est détectée sur la bouteille.",
                 "Éjecter la bouteille et contrôler l'étiqueteuse."),
}


def _iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / max(1, area(a) + area(b) - w * h)


def _is_deformed(bt, has_mask):
    """Détecte une déformation géométrique (bouteille écrasée ou forme anormale)."""
    x1, y1, x2, y2 = bt["box"]
    ratio = (x2 - x1) / max(1, y2 - y1)
    if ratio > 0.65 or ratio < 0.18:
        return True
    if has_mask:
        hull_area = cv2.contourArea(cv2.convexHull(bt["poly"]))
        if hull_area > 0 and cv2.contourArea(bt["poly"]) / hull_area < 0.82:
            return True
    return False


def parse(r, w, h, threshold):
    """Transforme la sortie YOLO en (bouteilles, défauts).
    Accepte un modèle de segmentation (masques) ou de détection (rectangles)."""
    items = []
    polys = r.masks.xy if r.masks is not None else None
    for i, (box, conf, cls) in enumerate(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                            r.boxes.cls.int().tolist())):
        x1, y1, x2, y2 = box = [round(v) for v in box]
        poly = (polys[i].astype(np.int32) if polys is not None else
                np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], np.int32))
        if len(poly) >= 3:
            items.append({"box": box, "conf": conf, "type": r.names[cls], "poly": poly})

    if not {"crumbled", "not-crumbled"} & set(r.names.values()):  # classes MVTec
        return ([d for d in items if d["type"] == "bottle" and d["conf"] >= 0.4],
                [d for d in items if d["type"] != "bottle"])

    # Ici la bouteille est annotée "crumbled" ou "not-crumbled"
    bottles = []
    for d in sorted(items, key=lambda d: -d["conf"]):
        if (d["type"] in ("crumbled", "not-crumbled") and d["conf"] >= 0.4
                and all(_iou(d["box"], b["box"]) < 0.5 for b in bottles)):
            bottles.append(d)
    found = [d for d in items if d["type"] in ("crumbled", "no-cap")]
    # regle prudente : conforme seulement si bouchon ET etiquette sont vus
    for bt in bottles:
        x1, y1, x2, y2 = bt["box"]
        bh = y2 - y1
        if x1 <= 2 or x2 >= w - 2:
            continue
        if (y1 > 2 and y2 < h - 2 and _is_deformed(bt, r.masks is not None)
                and not any(f["type"] == "crumbled" and _iou(f["box"], bt["box"]) > 0.3 for f in found)):
            found.append({**bt, "type": "crumbled", "conf": max(threshold, 0.85)})
        for name, miss, top, bottom in (("cap", "no-cap", y1 - 0.1 * bh, y1 + 0.25 * bh),
                                        ("label", "no-label", y1, y2)):
            if name not in r.names.values() or (name == "cap" and y1 <= 2):
                continue
            seen = any(d["type"] == name and d["conf"] >= threshold
                       and x1 <= (d["box"][0] + d["box"][2]) / 2 <= x2
                       and top <= (d["box"][1] + d["box"][3]) / 2 <= bottom for d in items)
            if not seen and not any(f["type"] == miss and _iou(f["box"], bt["box"]) > 0 for f in found):
                found.append({**bt, "type": miss})
    return bottles, found


def _b64(ext, img):
    mime = "png" if ext == ".png" else "jpeg"
    return f"data:image/{mime};base64," + base64.b64encode(cv2.imencode(ext, img)[1]).decode()


def _where(cx, cy, box):
    x1, y1, x2, y2 = box
    dx = (cx - (x1 + x2) / 2) / max(1, x2 - x1)
    dy = (cy - (y1 + y2) / 2) / max(1, y2 - y1)
    v = "en haut" if dy < -0.15 else "en bas" if dy > 0.15 else ""
    h = "à gauche" if dx < -0.15 else "à droite" if dx > 0.15 else ""
    return " ".join(s for s in (v, h) if s) or "au centre"


class Inspector:
    def __init__(self, weights, imgsz=640):
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.lock = threading.Lock()  # un modèle YOLO ne doit pas servir deux requêtes à la fois

    def analyze(self, img, threshold=0.25, render=True):
        h, w = img.shape[:2]
        with self.lock:
            r = self.model.predict(img, imgsz=self.imgsz, conf=min(0.05, threshold),
                                   retina_masks=True, verbose=False)[0]
        bottles, found = parse(r, w, h, threshold)

        defects = [d for d in found if d["conf"] >= threshold]
        score = max((d["conf"] for d in found), default=0.0)
        mask = np.zeros((h, w), np.uint8)
        for d in defects:
            cv2.fillPoly(mask, [d["poly"]], 255)

        def centre(d):
            x1, y1, x2, y2 = d["box"]
            return (x1 + x2) / 2, (y1 + y2) / 2

        def inside(d, b):
            cx, cy = centre(d)
            x1, y1, x2, y2 = b["box"]
            return x1 - 10 <= cx <= x2 + 10 and y1 - 10 <= cy <= y2 + 10

        out_defects, explanation = [], []
        for d in sorted(defects, key=lambda d: -d["conf"]):
            label, _, what, action = INFO[d["type"]]
            ref = next((b for b in bottles if inside(d, b)), None)
            box = ref["box"] if ref else [0, 0, w, h]
            area = cv2.contourArea(d["poly"])
            base = cv2.contourArea(ref["poly"]) if ref else w * h
            pct = round(100 * area / max(1, base), 1)
            where = _where(*centre(d), box)
            out_defects.append({"type": d["type"], "label": label, "score": round(d["conf"], 3),
                                "box": d["box"], "position": where, "area_percent": pct,
                                "explanation": None})
            text = (f"{label} {where}, sur environ {pct} % de la "
                    f"{'bouteille' if ref else 'image'} (confiance {d['conf']:.0%}). {what} {action}")
            out_defects[-1]["explanation"] = text
            explanation.append(text)

        out_bottles = []
        for b in bottles:
            mine = [d for d in found if inside(d, b)]
            s = max((d["conf"] for d in mine), default=0.0)
            best = max(mine, key=lambda d: d["conf"]) if mine else None
            x1, y1, x2, y2 = b["box"]
            out_bottles.append({
                "box": b["box"], "anomaly_score": round(s, 3),
                "status": "defective" if s >= threshold else "not_defective",
                "defect_type": best["type"] if s >= threshold else None,
                "explanation": [o["explanation"] for d, o in zip(
                    sorted(defects, key=lambda d: -d["conf"]), out_defects) if inside(d, b)]
                or [f"Aucun défaut au-dessus du seuil de {threshold:.0%}."],
                "full": x1 > 2 and y1 > 2 and x2 < w - 2 and y2 < h - 2})

        if defects:
            status = "defective"
        elif bottles:
            status = "not_defective"
            explanation = [f"Aucun défaut au-dessus du seuil de {threshold:.0%}."]
        else:
            status = None
            explanation = ["Aucune bouteille détectée : aucune décision."]
        result = {"status": status, "anomaly_score": round(score, 3),
                  "defect_type": out_defects[0]["type"] if out_defects else None,
                  "defects": out_defects, "bottles": out_bottles, "explanation": explanation}

        if render:
            view = img.copy()
            layer = img.copy()
            for d in defects:
                cv2.fillPoly(layer, [d["poly"]], INFO[d["type"]][1])
            view = cv2.addWeighted(layer, 0.45, view, 0.55, 0)
            t = max(2, w // 400)
            for b, o in zip(bottles, out_bottles):
                color = (0, 0, 230) if o["status"] == "defective" else (0, 170, 0)
                cv2.drawContours(view, [b["poly"]], -1, color, t)
            for d in defects:
                color = INFO[d["type"]][1]
                cv2.drawContours(view, [d["poly"]], -1, color, t)
                x1, y1 = d["box"][:2]
                cv2.putText(view, f"{d['type']} {d['conf']:.2f}", (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 1400), color, t, cv2.LINE_AA)
            result["mask"] = _b64(".png", mask)
            result["image"] = _b64(".jpg", view)
        return result
