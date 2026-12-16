import csv
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_h2 import concavity_guided_watershed_calibrated
from segmentation_baseline import extract_foreground_cielab


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Saf NumPy ile ikili sınıflandırma AUROC hesabı."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # Eşit skorlar için ortalama sıra
    uniq_vals, inv_idx, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for u_i, cnt in enumerate(counts):
            if cnt > 1:
                mask = inv_idx == u_i
                ranks[mask] = np.mean(ranks[mask])
    pos_rank_sum = np.sum(ranks[y_true == 1])
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def assign_batch_grade(broken_pct: float, stained_pct: float, foreign_pct: float) -> str:
    """Kalibrasyonsuz oranlarla ticari parti sınıfı kararı."""
    if foreign_pct <= 1.0 and broken_pct <= 8.0 and stained_pct <= 6.0:
        return "Sinif A"
    if foreign_pct <= 3.0 and broken_pct <= 18.0 and stained_pct <= 15.0:
        return "Sinif B"
    return "Ret"


def analyze_frame(bgr: np.ndarray, h2_params: dict):
    """Tek karede bölütleme, kalibrasyonsuz kusur ölçümü ve açık küme yabancı madde analizi."""
    t0 = time.perf_counter()
    fg = extract_foreground_cielab(bgr)
    raw_seg = concavity_guided_watershed_calibrated(fg, **h2_params)

    # Uyarlanabilir gürültü temizliği (medyan alanın %22'sinden küçük arka plan beneklerini ele)
    raw_ids, raw_counts = np.unique(raw_seg, return_counts=True)
    valid_raw = [(int(i), int(c)) for i, c in zip(raw_ids, raw_counts) if i > 0 and c >= 65]
    if not valid_raw:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return np.zeros_like(raw_seg), [], "Ret", elapsed_ms

    med_raw = float(np.median([c for _, c in valid_raw]))
    min_grain_px = max(65.0, 0.22 * med_raw)

    seg = np.zeros_like(raw_seg, dtype=np.int32)
    kept_areas = []
    nid = 1
    for oid, cnt in valid_raw:
        if cnt >= min_grain_px:
            seg[raw_seg == oid] = nid
            kept_areas.append(cnt)
            nid += 1

    if not kept_areas:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return seg, [], "Ret", elapsed_ms

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Ön-eleme: sağlam tane adaylarının medyan alan ve medyan CIELAB rengi
    areas_arr = np.asarray(kept_areas, dtype=np.float32)
    prelim_med_area = float(np.median(areas_arr))

    obj_feats = []
    core_labs = []
    core_areas = []
    core_l_stds = []

    for oid in range(1, nid):
        mask = seg == oid
        area = int(np.sum(mask))
        if area == 0:
            continue
        pix_lab = lab[mask]
        l_mean, a_mean, b_mean = np.mean(pix_lab, axis=0)
        l_std = float(np.std(pix_lab[:, 0]))

        ys, xs = np.where(mask)
        pts = np.column_stack([xs, ys]).astype(np.int32)
        hull = cv2.convexHull(pts)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area) / hull_area if hull_area > 0 else 1.0

        rect = cv2.minAreaRect(pts)
        rw, rh = rect[1]
        short_s = max(1.0, min(rw, rh))
        long_s = max(rw, rh)
        aspect_ratio = float(long_s / short_s)

        obj_feats.append({
            "id": oid,
            "area": area,
            "lab_mean": np.array([l_mean, a_mean, b_mean], dtype=np.float32),
            "l_std": l_std,
            "solidity": solidity,
            "aspect_ratio": aspect_ratio,
        })

        if 0.65 * prelim_med_area <= area <= 1.45 * prelim_med_area:
            core_labs.append([l_mean, a_mean, b_mean])
            core_areas.append(area)
            core_l_stds.append(l_std)

    if len(core_labs) >= 5:
        ref_lab = np.median(np.asarray(core_labs, dtype=np.float32), axis=0)
        a_med = float(np.median(core_areas))
        ref_l_std = float(np.median(core_l_stds))
        mad_l_std = max(2.0, float(np.median(np.abs(np.asarray(core_l_stds) - ref_l_std))))
    else:
        all_labs = np.asarray([o["lab_mean"] for o in obj_feats], dtype=np.float32)
        ref_lab = np.median(all_labs, axis=0)
        a_med = prelim_med_area
        ref_l_std = float(np.median([o["l_std"] for o in obj_feats]))
        mad_l_std = 3.0

    # CIELAB Delta-E hesapla ve çekirdek dağılım ölçeğini çıkar
    for o in obj_feats:
        o["delta_e"] = float(np.linalg.norm(o["lab_mean"] - ref_lab))
        o["area_ratio"] = float(o["area"]) / max(1.0, a_med)

    core_des = [o["delta_e"] for o in obj_feats if 0.65 <= o["area_ratio"] <= 1.45]
    med_de = float(np.median(core_des)) if core_des else 4.0
    mad_de = max(1.5, float(np.median(np.abs(np.asarray(core_des) - med_de)))) if core_des else 2.5

    # 1: Sağlam, 2: Kırık, 3: Lekeli, 4: Açık Küme Yabancı Madde
    for o in obj_feats:
        z_color = max(0.0, (o["delta_e"] - med_de) / (1.4826 * mad_de))
        z_tex = max(0.0, (o["l_std"] - ref_l_std) / (1.4826 * mad_l_std))
        shape_pen = 0.0
        if o["solidity"] < 0.78:
            shape_pen += (0.78 - o["solidity"]) * 12.0
        if o["aspect_ratio"] > 5.2:
            shape_pen += (o["aspect_ratio"] - 5.2) * 1.2
        if o["area_ratio"] > 1.65 or o["area_ratio"] < 0.28:
            shape_pen += 1.5

        anomaly_score = 0.55 * z_color + 0.25 * z_tex + 0.20 * shape_pen
        o["anomaly_score"] = float(anomaly_score)

        if anomaly_score >= 2.85 or o["delta_e"] >= max(24.0, med_de + 5.5 * mad_de):
            o["pred_class"] = 4  # Açık küme yabancı madde (taş / sap)
        elif o["area_ratio"] < 0.66:
            o["pred_class"] = 2  # Kırık tane
        elif o["delta_e"] >= max(10.5, med_de + 2.4 * mad_de) or o["l_std"] >= ref_l_std + 3.2 * mad_l_std:
            o["pred_class"] = 3  # Lekeli tane
        else:
            o["pred_class"] = 1  # Sağlam tane

    total_n = max(1, len(obj_feats))
    n_broken = sum(1 for o in obj_feats if o["pred_class"] == 2)
    n_stained = sum(1 for o in obj_feats if o["pred_class"] == 3)
    n_foreign = sum(1 for o in obj_feats if o["pred_class"] == 4)

    grade = assign_batch_grade(
        100.0 * n_broken / total_n,
        100.0 * n_stained / total_n,
        100.0 * n_foreign / total_n,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return seg, obj_feats, grade, elapsed_ms


def load_gt_objects(mode_dir: Path, stem: str):
    """Yer-gerçeği örnek ve anlamsal maskelerinden sınıf sayılarını çıkarır."""
    inst = cv2.imread(str(mode_dir / "instance_masks" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
    sem_path = mode_dir / "semantic_masks" / f"{stem}.png"
    sem = cv2.imread(str(sem_path), cv2.IMREAD_UNCHANGED) if sem_path.exists() else None

    gt_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    if inst is not None and sem is not None:
        for iid in np.unique(inst):
            if iid <= 0:
                continue
            vals, cnts = np.unique(sem[inst == iid], return_counts=True)
            valid = [(int(v), int(c)) for v, c in zip(vals, cnts) if v > 0]
            if valid:
                cls_id = max(valid, key=lambda x: x[1])[0]
                if cls_id in gt_counts:
                    gt_counts[cls_id] += 1
    else:
        with open(mode_dir / "annotations" / f"{stem}.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        for obj in meta.get("objects", meta.get("instances", [])):
            c = int(obj.get("class_id", obj.get("category_id", 1)))
            if c in gt_counts:
                gt_counts[c] += 1

    total_gt = max(1, sum(gt_counts.values()))
    gt_grade = assign_batch_grade(
        100.0 * gt_counts[2] / total_gt,
        100.0 * gt_counts[3] / total_gt,
        100.0 * gt_counts[4] / total_gt,
    )
    return inst, sem, gt_counts, gt_grade


def main():
    root = Path(__file__).resolve().parents[1]
    test_dir = root / "data" / "synthetic" / "test"
    out_dir = root / "reports" / "ara_rapor_2_ciktilari"
    out_dir.mkdir(parents=True, exist_ok=True)

    params_path = out_dir / "h2_best_params.json"
    if params_path.exists():
        with open(params_path, "r", encoding="utf-8") as f:
            h2_params = json.load(f)
    else:
        h2_params = {
            "max_defect_px": 5.5,
            "min_solidity": 0.84,
            "max_area_ratio": 1.55,
            "min_peak_dist": 8,
            "threshold_rel": 0.42,
        }

    modes = ["sparse", "touching", "clustered"]
    summary_rows = []
    all_y_true_foreign = []
    all_y_score_foreign = []
    all_y_pred_foreign = []
    all_grade_hits = []
    all_times = []
    all_count_errs = []
    all_broken_errs = []
    all_stained_errs = []

    sample_saved = False

    print("H3 Kalibrasyonsuz Kalite Derecelendirme & Açık Küme Yabancı Madde Testi (45 Kare)...\n")
    for mode in modes:
        mode_dir = test_dir / mode
        cnt_errs, brk_errs, stn_errs, grade_hits, times = [], [], [], [], []
        y_t_f, y_s_f, y_p_f = [], [], []

        for idx, img_path in enumerate(sorted((mode_dir / "images").glob("*.png"))):
            bgr = cv2.imread(str(img_path))
            inst_gt, sem_gt, gt_counts, gt_grade = load_gt_objects(mode_dir, img_path.stem)
            seg, obj_feats, pred_grade, elapsed_ms = analyze_frame(bgr, h2_params)

            pred_total = len(obj_feats)
            gt_total = sum(gt_counts.values())
            pred_brk = sum(1 for o in obj_feats if o["pred_class"] == 2)
            pred_stn = sum(1 for o in obj_feats if o["pred_class"] == 3)

            cnt_errs.append(abs(pred_total - gt_total))
            brk_errs.append(abs(pred_brk - gt_counts[2]))
            stn_errs.append(abs(pred_stn - gt_counts[3]))
            grade_hits.append(int(pred_grade == gt_grade))
            times.append(elapsed_ms)

            # Nesne düzeyinde açık küme yabancı madde (Class 4) eşleştirmesi
            for o in obj_feats:
                oid = o["id"]
                is_gt_foreign = 0
                if sem_gt is not None:
                    sem_vals = sem_gt[seg == oid]
                    if sem_vals.size > 0 and (np.mean(sem_vals == 4) >= 0.35):
                        is_gt_foreign = 1
                y_t_f.append(is_gt_foreign)
                y_s_f.append(o["anomaly_score"])
                y_p_f.append(int(o["pred_class"] == 4))

            if mode == "touching" and idx == 0 and not sample_saved:
                vis = np.zeros_like(bgr)
                palette = {
                    1: (80, 200, 120),   # Sağlam -> Yeşil
                    2: (40, 165, 255),   # Kırık -> Turuncu
                    3: (210, 90, 180),   # Lekeli -> Mor
                    4: (50, 50, 245),    # Yabancı Madde -> Kırmızı
                }
                for o in obj_feats:
                    vis[seg == o["id"]] = palette[o["pred_class"]]

                fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
                axes[0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                axes[0].set_title(f"1. Giriş Karesi ({mode})\nGerçek: {gt_total} | Sınıf: {gt_grade}")
                axes[1].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
                axes[1].set_title(f"2. Kalibrasyonsuz Kalite & Açık Küme\nTahmin: {pred_total} | Sınıf: {pred_grade}")
                axes[2].axis("off")
                patches = [
                    mpatches.Patch(color="#78C850", label=f"Sağlam Tane ({sum(1 for o in obj_feats if o['pred_class']==1)})"),
                    mpatches.Patch(color="#FFA528", label=f"Kırık Tane ({pred_brk})"),
                    mpatches.Patch(color="#B45AD2", label=f"Lekeli Tane ({pred_stn})"),
                    mpatches.Patch(color="#F53232", label=f"Açık Küme Yabancı Madde ({sum(1 for o in obj_feats if o['pred_class']==4)})"),
                ]
                axes[2].legend(handles=patches, loc="center", frameon=True, fontsize=10)
                axes[2].set_title("3. Parti Derecelendirme Özeti")
                for ax in axes[:2]:
                    ax.axis("off")
                plt.tight_layout()
                plt.savefig(out_dir / "h3_kalite_analizi_ornek.png", dpi=180)
                plt.close(fig)
                sample_saved = True

        y_t_arr = np.asarray(y_t_f)
        y_p_arr = np.asarray(y_p_f)
        tp = int(np.sum((y_t_arr == 1) & (y_p_arr == 1)))
        fp = int(np.sum((y_t_arr == 0) & (y_p_arr == 1)))
        fn = int(np.sum((y_t_arr == 1) & (y_p_arr == 0)))
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        auroc = compute_auroc(y_t_arr, np.asarray(y_s_f))

        row = [
            mode,
            15,
            round(float(np.mean(cnt_errs)), 2),
            round(float(np.mean(brk_errs)), 2),
            round(float(np.mean(stn_errs)), 2),
            round(f1, 3),
            round(auroc, 3),
            round(100.0 * float(np.mean(grade_hits)), 1),
            round(float(np.mean(times)), 1),
        ]
        summary_rows.append(row)
        print(
            f"{mode:10s} | Sayım MAE: {row[2]:5.2f} | Kırık MAE: {row[3]:4.2f} | "
            f"Leke MAE: {row[4]:4.2f} | Yabancı F1: {row[5]:.3f} | AUROC: {row[6]:.3f} | "
            f"Sınıf Doğr.: %{row[7]:5.1f} | CPU: {row[8]:5.1f} ms"
        )

        all_y_true_foreign.extend(y_t_f)
        all_y_score_foreign.extend(y_s_f)
        all_y_pred_foreign.extend(y_p_f)
        all_grade_hits.extend(grade_hits)
        all_times.extend(times)
        all_count_errs.extend(cnt_errs)
        all_broken_errs.extend(brk_errs)
        all_stained_errs.extend(stn_errs)

    yt_all = np.asarray(all_y_true_foreign)
    yp_all = np.asarray(all_y_pred_foreign)
    tp = int(np.sum((yt_all == 1) & (yp_all == 1)))
    fp = int(np.sum((yt_all == 0) & (yp_all == 1)))
    fn = int(np.sum((yt_all == 1) & (yp_all == 0)))
    overall_f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    overall_auroc = compute_auroc(yt_all, np.asarray(all_y_score_foreign))

    overall_row = [
        "GENEL_ORT",
        45,
        round(float(np.mean(all_count_errs)), 2),
        round(float(np.mean(all_broken_errs)), 2),
        round(float(np.mean(all_stained_errs)), 2),
        round(overall_f1, 3),
        round(overall_auroc, 3),
        round(100.0 * float(np.mean(all_grade_hits)), 1),
        round(float(np.mean(all_times)), 1),
    ]
    summary_rows.append(overall_row)
    print("-" * 105)
    print(
        f"{overall_row[0]:10s} | Sayım MAE: {overall_row[2]:5.2f} | Kırık MAE: {overall_row[3]:4.2f} | "
        f"Leke MAE: {overall_row[4]:4.2f} | Yabancı F1: {overall_row[5]:.3f} | AUROC: {overall_row[6]:.3f} | "
        f"Sınıf Doğr.: %{overall_row[7]:5.1f} | CPU: {overall_row[8]:5.1f} ms"
    )

    with open(out_dir / "h3_quality_grading_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "senaryo", "kare_sayisi", "sayim_MAE", "kirik_MAE", "leke_MAE",
            "yabanci_madde_F1", "yabanci_madde_AUROC", "parti_sinif_dogruluk_yuzde", "cpu_sure_ms"
        ])
        w.writerows(summary_rows)

    print(f"\nH3 sonuçları kaydedildi: {out_dir}")


if __name__ == "__main__":
    main()
