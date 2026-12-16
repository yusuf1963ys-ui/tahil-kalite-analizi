import csv
import itertools
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from segmentation_baseline import extract_foreground_cielab, standard_watershed


def get_gt_count(mode_dir: Path, stem: str) -> int:
    inst_path = mode_dir / "instance_masks" / f"{stem}.png"
    if inst_path.exists():
        inst = cv2.imread(str(inst_path), cv2.IMREAD_UNCHANGED)
        if inst is not None:
            return int(np.sum(np.unique(inst) > 0))
    ann_path = mode_dir / "annotations" / f"{stem}.json"
    with open(ann_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    for k in ("total_objects", "object_count", "grain_count", "count", "gt_count"):
        if k in meta:
            return int(meta[k])
    if "objects" in meta:
        return len(meta["objects"])
    return len(meta.get("instances", []))


def concavity_guided_watershed_calibrated(
    fg: np.ndarray,
    max_defect_px: float = 5.5,
    min_solidity: float = 0.86,
    max_area_ratio: float = 1.60,
    min_peak_dist: int = 7,
    threshold_rel: float = 0.42,
) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    areas = [
        stats[i, cv2.CC_STAT_AREA]
        for i in range(1, num_labels)
        if stats[i, cv2.CC_STAT_AREA] >= 65
    ]
    if not areas:
        return np.zeros_like(fg, dtype=np.int32)

    med_area = float(np.median(areas))
    out_seg = np.zeros_like(fg, dtype=np.int32)
    next_id = 1
    h_img, w_img = fg.shape

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 65:
            continue

        x = max(0, int(stats[lbl, cv2.CC_STAT_LEFT]) - 2)
        y = max(0, int(stats[lbl, cv2.CC_STAT_TOP]) - 2)
        w = min(w_img - x, int(stats[lbl, cv2.CC_STAT_WIDTH]) + 4)
        h = min(h_img - y, int(stats[lbl, cv2.CC_STAT_HEIGHT]) + 4)

        comp_mask = (labels[y : y + h, x : x + w] == lbl).astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area) / hull_area if hull_area > 0 else 1.0

        max_depth = 0.0
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        if hull_idx is not None and len(hull_idx) >= 3:
            defects = cv2.convexityDefects(cnt, hull_idx)
            if defects is not None and defects.size > 0:
                defects = defects.reshape(-1, 4)
                max_depth = float(defects[:, 3].max()) / 256.0

        is_single = (
            area <= max_area_ratio * med_area
            and solidity >= min_solidity
            and max_depth <= max_defect_px
        )

        if is_single:
            out_seg[y : y + h, x : x + w][comp_mask > 0] = next_id
            next_id += 1
        else:
            dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
            dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)
            coords = peak_local_max(
                dist_smooth,
                min_distance=min_peak_dist,
                threshold_rel=threshold_rel,
                labels=(comp_mask > 0),
            )
            if len(coords) <= 1:
                out_seg[y : y + h, x : x + w][comp_mask > 0] = next_id
                next_id += 1
            else:
                markers = np.zeros(comp_mask.shape, dtype=np.int32)
                for idx, (r, c) in enumerate(coords, start=1):
                    markers[r, c] = idx
                local_ws = watershed(-dist_smooth, markers, mask=(comp_mask > 0))
                for ws_id in np.unique(local_ws):
                    if ws_id <= 0:
                        continue
                    out_seg[y : y + h, x : x + w][local_ws == ws_id] = next_id
                    next_id += 1

    return out_seg


def preload_split(split_dir: Path):
    modes = ["sparse", "touching", "clustered"]
    cache = {m: [] for m in modes}
    for mode in modes:
        mode_dir = split_dir / mode
        for img_path in sorted((mode_dir / "images").glob("*.png")):
            bgr = cv2.imread(str(img_path))
            fg = extract_foreground_cielab(bgr)
            gt_count = get_gt_count(mode_dir, img_path.stem)
            cache[mode].append((img_path.stem, bgr, fg, gt_count))
    return cache


def evaluate_params(cache, params: dict):
    maes = {}
    for mode, items in cache.items():
        errs = []
        for _, _, fg, gt_count in items:
            seg = concavity_guided_watershed_calibrated(fg, **params)
            pred = int(seg.max())
            errs.append(abs(pred - gt_count))
        maes[mode] = float(np.mean(errs))
    maes["mean_all"] = float(np.mean([maes["sparse"], maes["touching"], maes["clustered"]]))
    return maes


def main():
    root = Path(__file__).resolve().parents[1]
    val_dir = root / "data" / "synthetic" / "val"
    test_dir = root / "data" / "synthetic" / "test"
    out_dir = root / "reports" / "ara_rapor_2_ciktilari"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/3: Doğrulama (val) ön plan maskeleri yükleniyor...")
    val_cache = preload_split(val_dir)

    grid = list(
        itertools.product(
            [4.5, 5.5, 6.5],
            [0.84, 0.88],
            [1.55, 1.70],
            [6, 8],
        )
    )

    print(f"2/3: {len(grid)} parametre kombinasyonu val kümesinde (30 kare) taranıyor...")
    grid_rows = []
    best_params = None
    best_score = float("inf")

    for max_def, min_sol, max_ar, min_pd in grid:
        params = {
            "max_defect_px": max_def,
            "min_solidity": min_sol,
            "max_area_ratio": max_ar,
            "min_peak_dist": min_pd,
            "threshold_rel": 0.42,
        }
        res = evaluate_params(val_cache, params)
        grid_rows.append([
            max_def, min_sol, max_ar, min_pd,
            round(res["sparse"], 2),
            round(res["touching"], 2),
            round(res["clustered"], 2),
            round(res["mean_all"], 2),
        ])
        if res["mean_all"] < best_score:
            best_score = res["mean_all"]
            best_params = params

    grid_rows.sort(key=lambda r: r[-1])
    with open(out_dir / "h2_val_calibration_grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["max_defect_px", "min_solidity", "max_area_ratio", "min_peak_dist", "val_sparse_MAE", "val_touching_MAE", "val_clustered_MAE", "val_mean_MAE"])
        w.writerows(grid_rows)

    with open(out_dir / "h2_best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    print("\nEn iyi doğrulama (val) parametreleri:", best_params)
    print(f"Val Ortalama MAE: {best_score:.2f}")

    print("\n3/3: Bağımsız test kümesinde (45 kare) kalibrasyon sonrası değerlendirme yapılıyor...")
    test_cache = preload_split(test_dir)
    uncal_params = {
        "max_defect_px": 3.5,
        "min_solidity": 0.91,
        "max_area_ratio": 1.48,
        "min_peak_dist": 5,
        "threshold_rel": 0.35,
    }
    test_uncal = evaluate_params(test_cache, uncal_params)
    test_cal = evaluate_params(test_cache, best_params)

    std_maes = {}
    for mode, items in test_cache.items():
        errs = [abs(int(standard_watershed(fg).max()) - gt) for _, _, fg, gt in items]
        std_maes[mode] = float(np.mean(errs))

    comp_rows = []
    print("\n--- TEST KÜMESİ (45 KARE) KALİBRASYON SONUÇLARI ---")
    for mode in ["sparse", "touching", "clustered"]:
        s_m = std_maes[mode]
        u_m = test_uncal[mode]
        c_m = test_cal[mode]
        impr_vs_std = ((s_m - c_m) / s_m * 100.0) if s_m > 0 else 0.0
        comp_rows.append([mode, 15, round(s_m, 2), round(u_m, 2), round(c_m, 2), round(impr_vs_std, 1)])
        print(f"{mode:10s} | Standart: {s_m:6.2f} | İlk H2: {u_m:6.2f} | Kalibre H2: {c_m:6.2f} | Toplam İyileşme: %{impr_vs_std:.1f}")

    with open(out_dir / "h2_calibrated_test_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["senaryo", "kare_sayisi", "standart_MAE", "ilk_icbukeylik_MAE", "kalibre_icbukeylik_MAE", "standarta_gore_iyilesme_yuzde"])
        w.writerows(comp_rows)

    modes_tr = ["Seyrek (sparse)", "Temaslı (touching)", "Yoğun Öbekli (clustered)"]
    x_pos = np.arange(len(modes_tr))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x_pos - width, [std_maes[m] for m in ["sparse", "touching", "clustered"]], width, label="Standart Watershed", color="#94A3B8")
    ax.bar(x_pos, [test_uncal[m] for m in ["sparse", "touching", "clustered"]], width, label="İlk İçbükeylik Watershed (1. Rapor)", color="#3B82F6")
    ax.bar(x_pos + width, [test_cal[m] for m in ["sparse", "touching", "clustered"]], width, label="Kalibre İçbükeylik Watershed (2. Rapor)", color="#10B981")
    ax.set_ylabel("Ortalama Mutlak Sayım Hatası (MAE)")
    ax.set_title("H2 Parametre Kalibrasyonu Öncesi ve Sonrası Test Kümesi MAE Karşılaştırması")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(modes_tr)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "h2_kalibrasyon_etkisi.png", dpi=180)
    plt.close(fig)
    print(f"\nÇıktılar kaydedildi: {out_dir}")


if __name__ == "__main__":
    main()
