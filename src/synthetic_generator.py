import os
import json
import glob
import random
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np


def extract_single_grain(image_path: str):
    """Tekil pirinç görüntüsünden Otsu eşikleme ve en büyük kontur ile tane + maske çıkarır."""
    img = cv2.imread(image_path)
    if img is None:
        return None, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 80:
        return None, None

    mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)

    x, y, w, h = cv2.boundingRect(largest)
    pad = 2
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    return img[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def make_broken_grain(patch: np.ndarray, mask: np.ndarray, rng: random.Random):
    """Sağlam taneyi eğik bir kırılma hattı boyunca bölerek kırık tane (class=2) oluşturur."""
    h, w = mask.shape
    cut_y = int(h * rng.uniform(0.38, 0.58))
    slope = rng.uniform(-0.25, 0.25)
    yy, xx = np.mgrid[0:h, 0:w]
    keep = yy <= (cut_y + slope * (xx - w / 2.0))
    new_mask = np.where(keep, mask, 0).astype(np.uint8)
    new_patch = patch.copy()
    new_patch[new_mask == 0] = 0
    return new_patch, new_mask


def make_stained_grain(patch: np.ndarray, mask: np.ndarray, rng: random.Random):
    """CIELAB uzayında pigment kayması ve yerel kararma ile lekeli tane (class=3) oluşturur."""
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return patch, mask
    idx = rng.randint(0, len(ys) - 1)
    cy, cx = ys[idx], xs[idx]
    rad = rng.uniform(4.0, 9.0)

    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    spot = np.exp(-(dist ** 2) / (2.0 * (rad ** 2))) * (mask > 0)

    lab[:, :, 0] -= spot * rng.uniform(35.0, 65.0)
    lab[:, :, 1] += spot * rng.uniform(10.0, 22.0)
    lab[:, :, 2] += spot * rng.uniform(18.0, 35.0)
    lab = np.clip(lab, 0, 255).astype(np.uint8)
    stained = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    stained[mask == 0] = 0
    return stained, mask


def make_foreign_matter(rng: random.Random):
    """Eğitimde bulunmayan açık küme yabancı madde (taş, toprak, sap - class=4) üretir."""
    kind = rng.choice(["stone", "stem"])
    if kind == "stone":
        size = rng.randint(24, 42)
        patch = np.zeros((size, size, 3), dtype=np.uint8)
        mask = np.zeros((size, size), dtype=np.uint8)
        angles = sorted([rng.uniform(0, 2 * np.pi) for _ in range(rng.randint(6, 9))])
        pts = []
        c = size // 2
        for ang in angles:
            r = rng.uniform(size * 0.25, size * 0.45)
            pts.append([int(c + r * np.cos(ang)), int(c + r * np.sin(ang))])
        pts = np.array([pts], dtype=np.int32)
        cv2.fillPoly(mask, pts, 255)
        color = (rng.randint(55, 115), rng.randint(60, 120), rng.randint(65, 130))
        cv2.fillPoly(patch, pts, color)
    else:
        h, w = rng.randint(55, 85), rng.randint(8, 13)
        patch = np.zeros((h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(mask, (2, 2), (w - 3, h - 3), 255, -1)
        color = (rng.randint(45, 95), rng.randint(95, 145), rng.randint(115, 165))
        cv2.rectangle(patch, (2, 2), (w - 3, h - 3), color, -1)

    tex = np.random.normal(0, 12, patch.shape).astype(np.int16)
    patch = np.clip(patch.astype(np.int16) + tex, 0, 255).astype(np.uint8)
    patch[mask == 0] = 0
    return patch, mask


def rotate_patch(patch: np.ndarray, mask: np.ndarray, angle: float):
    h, w = mask.shape
    diag = int(np.ceil(np.sqrt(h * h + w * w))) + 4
    pad_p = np.zeros((diag, diag, 3), dtype=np.uint8)
    pad_m = np.zeros((diag, diag), dtype=np.uint8)
    y0, x0 = (diag - h) // 2, (diag - w) // 2
    pad_p[y0:y0 + h, x0:x0 + w] = patch
    pad_m[y0:y0 + h, x0:x0 + w] = mask

    M = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle, 1.0)
    rot_p = cv2.warpAffine(pad_p, M, (diag, diag), flags=cv2.INTER_LINEAR)
    rot_m = cv2.warpAffine(pad_m, M, (diag, diag), flags=cv2.INTER_NEAREST)

    ys, xs = np.where(rot_m > 0)
    if len(ys) == 0:
        return patch, mask
    return rot_p[ys.min():ys.max() + 1, xs.min():xs.max() + 1], rot_m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def synthesize_frame(grain_pool, mode: str, canvas_size: int, target_count: int, seed: int):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    bg_val = rng.randint(22, 38)
    canvas = np.full((canvas_size, canvas_size, 3), bg_val, dtype=np.uint8)
    bg_noise = np_rng.normal(0, 2.5, canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + bg_noise, 0, 255).astype(np.uint8)

    instance_mask = np.zeros((canvas_size, canvas_size), dtype=np.uint16)
    semantic_mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    max_overlap_ratio = {"sparse": 0.0, "touching": 0.08, "clustered": 0.25}[mode]
    placed_records = []
    anchors = []

    for _ in range(target_count):
        roll = rng.random()
        if roll < 0.05:
            patch, mask = make_foreign_matter(rng)
            sem_class = 4
        else:
            src_p, src_m = rng.choice(grain_pool)
            patch, mask = src_p.copy(), src_m.copy()
            if roll < 0.17:
                patch, mask = make_broken_grain(patch, mask, rng)
                sem_class = 2
            elif roll < 0.27:
                patch, mask = make_stained_grain(patch, mask, rng)
                sem_class = 3
            else:
                sem_class = 1

        patch, mask = rotate_patch(patch, mask, rng.uniform(0, 360))
        ph, pw = mask.shape
        if ph >= canvas_size - 20 or pw >= canvas_size - 20:
            continue

        for _ in range(120):
            if mode in ("touching", "clustered") and anchors and rng.random() < 0.78:
                ax, ay = rng.choice(anchors)
                spread = 38 if mode == "touching" else 26
                x = int(np.clip(ax + rng.randint(-spread, spread), 10, canvas_size - pw - 10))
                y = int(np.clip(ay + rng.randint(-spread, spread), 10, canvas_size - ph - 10))
            else:
                x = rng.randint(10, canvas_size - pw - 10)
                y = rng.randint(10, canvas_size - ph - 10)

            roi_inst = instance_mask[y:y + ph, x:x + pw]
            grain_pixels = np.count_nonzero(mask)
            if grain_pixels == 0:
                continue

            if mode == "sparse":
                dilated = cv2.dilate(mask, np.ones((11, 11), np.uint8))
                if np.any(roi_inst[dilated > 0] > 0):
                    continue
            else:
                overlap_pixels = np.count_nonzero((roi_inst > 0) & (mask > 0))
                if (overlap_pixels / grain_pixels) > max_overlap_ratio:
                    continue

            inst_id = len(placed_records) + 1
            fg = mask > 0
            roi_canvas = canvas[y:y + ph, x:x + pw]
            roi_canvas[fg] = patch[fg]
            canvas[y:y + ph, x:x + pw] = roi_canvas

            roi_inst[fg] = inst_id
            instance_mask[y:y + ph, x:x + pw] = roi_inst

            roi_sem = semantic_mask[y:y + ph, x:x + pw]
            roi_sem[fg] = sem_class
            semantic_mask[y:y + ph, x:x + pw] = roi_sem

            anchors.append((x + pw // 2, y + ph // 2))
            placed_records.append({
                "instance_id": inst_id,
                "semantic_class": sem_class,
                "pixel_area": int(grain_pixels),
                "bbox": [int(x), int(y), int(pw), int(ph)]
            })
            break

    fg_all = (instance_mask > 0).astype(np.uint8) * 255
    halo = cv2.dilate(fg_all, np.ones((9, 9), np.uint8)) - fg_all
    shadow_map = cv2.GaussianBlur(halo.astype(np.float32) / 255.0, (11, 11), 0)

    yy, xx = np.mgrid[0:canvas_size, 0:canvas_size].astype(np.float32)
    illum_grad = 1.0 + rng.uniform(-0.14, 0.14) * ((xx - canvas_size / 2.0) / (canvas_size / 2.0))

    lab = cv2.cvtColor(canvas, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] = lab[:, :, 0] * illum_grad - shadow_map * rng.uniform(12.0, 22.0)
    canvas = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    intact_areas = [r["pixel_area"] for r in placed_records if r["semantic_class"] == 1]
    median_ref_area = float(np.median(intact_areas)) if intact_areas else 0.0
    total = len(placed_records)
    counts = {c: sum(1 for r in placed_records if r["semantic_class"] == c) for c in [1, 2, 3, 4]}

    broken_pct = (counts[2] / total * 100.0) if total else 0.0
    stained_pct = (counts[3] / total * 100.0) if total else 0.0
    foreign_pct = (counts[4] / total * 100.0) if total else 0.0

    if foreign_pct > 2.0 or broken_pct > 12.0 or stained_pct > 10.0:
        grade = "Ret"
    elif broken_pct > 5.0 or stained_pct > 4.0 or foreign_pct > 0.0:
        grade = "Sinif B"
    else:
        grade = "Sinif A"

    meta = {
        "mode": mode,
        "total_objects": total,
        "intact_count": counts[1],
        "broken_count": counts[2],
        "stained_count": counts[3],
        "foreign_matter_count": counts[4],
        "broken_pct": round(broken_pct, 2),
        "stained_pct": round(stained_pct, 2),
        "foreign_pct": round(foreign_pct, 2),
        "median_intact_pixel_area": round(median_ref_area, 1),
        "ground_truth_grade": grade,
        "instances": placed_records,
    }
    return canvas, instance_mask, semantic_mask, meta


def main():
    parser = argparse.ArgumentParser(description="Sentetik Çoklu-Tane Stres Üreteci")
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--per_mode", type=int, default=20)
    parser.add_argument("--canvas_size", type=int, default=640)
    parser.add_argument("--grains_per_frame", type=int, default=65)
    args = parser.parse_args()

    rng = random.Random(42)
    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        image_paths.extend(glob.glob(os.path.join(args.input_dir, "**", ext), recursive=True))
    image_paths = sorted(image_paths)
    rng.shuffle(image_paths)

    grain_pool = []
    for p in image_paths[:2000]:
        patch, mask = extract_single_grain(p)
        if patch is not None:
            grain_pool.append((patch, mask))

    if not grain_pool:
        raise RuntimeError(f"{args.input_dir} içinde geçerli pirinç görüntüsü bulunamadı.")

    print(f"[{args.input_dir}] Yuklenen tekil tane havuzu: {len(grain_pool)} ornek")

    summary_rows = []
    for mode in ["sparse", "touching", "clustered"]:
        for sub in ["images", "instance_masks", "semantic_masks", "annotations"]:
            Path(args.output_dir, mode, sub).mkdir(parents=True, exist_ok=True)

        for i in range(args.per_mode):
            seed = abs(hash((args.output_dir, mode, i))) % (2**31)
            img, inst_m, sem_m, meta = synthesize_frame(
                grain_pool, mode, args.canvas_size, args.grains_per_frame, seed
            )
            stem = f"{mode}_{i:04d}"
            cv2.imwrite(str(Path(args.output_dir, mode, "images", f"{stem}.png")), img)
            cv2.imwrite(str(Path(args.output_dir, mode, "instance_masks", f"{stem}.png")), inst_m)
            cv2.imwrite(str(Path(args.output_dir, mode, "semantic_masks", f"{stem}.png")), sem_m)
            with open(Path(args.output_dir, mode, "annotations", f"{stem}.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            summary_rows.append([
                stem, mode, meta["total_objects"], meta["intact_count"],
                meta["broken_count"], meta["stained_count"], meta["foreign_matter_count"],
                meta["broken_pct"], meta["stained_pct"], meta["foreign_pct"], meta["ground_truth_grade"]
            ])

    csv_path = Path(args.output_dir, "summary_stats.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_id", "mode", "total_objects", "intact", "broken",
            "stained", "foreign_matter", "broken_pct", "stained_pct", "foreign_pct", "grade"
        ])
        writer.writerows(summary_rows)

    print(f"Tamamlandi -> {csv_path}")


if __name__ == "__main__":
    main()
