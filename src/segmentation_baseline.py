import csv
import glob
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def extract_foreground_cielab(bgr: np.ndarray) -> np.ndarray:
    """CIELAB L* kanalında aydınlatma düzleştirme ve Otsu ile gölge-dirençli maske üretir."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)

    # Geniş çekirdekli morfolojik açma ile yavaş aydınlatma gradyanını kestir
    bg_est = cv2.GaussianBlur(l_ch, (61, 61), 0)
    l_corr = np.clip(l_ch - bg_est + np.median(bg_est), 0, 255).astype(np.uint8)

    blur = cv2.GaussianBlur(l_corr, (5, 5), 0)
    _, fg = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    clean = np.zeros_like(fg)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= 65:
            clean[labels == lbl] = 255
    return clean


def standard_watershed(fg: np.ndarray) -> np.ndarray:
    """Standart mesafe dönüşümlü Watershed (uzunsu tanelerde aşırı bölme eğilimli referans)."""
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)
    coords = peak_local_max(dist_smooth, min_distance=5, labels=(fg > 0))

    markers = np.zeros(fg.shape, dtype=np.int32)
    for idx, (r, c) in enumerate(coords, start=1):
        markers[r, c] = idx

    if markers.max() == 0:
        return np.zeros_like(fg, dtype=np.int32)

    return watershed(-dist_smooth, markers, mask=(fg > 0))


def concavity_guided_watershed(fg: np.ndarray) -> np.ndarray:
    """
    İçbükeylik noktası (concavity defects) ve medyan alan kısıtlı işaretçi kontrollü Watershed.
    Tekil uzunsu taneleri tek işaretçi olarak korur; yalnızca temaslı/öbekli bileşenleri böler.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= 65]
    if not areas:
        return np.zeros_like(fg, dtype=np.int32)

    med_area = float(np.median(areas))
    min_peak_dist = max(8, int(0.42 * np.sqrt(med_area)))

    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (7, 7), 0)

    markers = np.zeros(fg.shape, dtype=np.int32)
    next_id = 1

    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < 65:
            continue

        comp_mask = np.uint8(labels == lbl) * 255
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        hull_pts = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull_pts)
        solidity = (area / hull_area) if hull_area > 0 else 1.0

        # İçbükeylik derinliklerini (concavity defects) hesapla
        deep_defects = 0
        if len(cnt) >= 5:
            try:
                hull_idx = cv2.convexHull(cnt, returnPoints=False)
                if hull_idx is not None and len(hull_idx) >= 3:
                    defects = cv2.convexityDefects(cnt, hull_idx)
                    if defects is not None:
                        for d in defects.reshape(-1, 4):
                            depth_px = d[3] / 256.0
                            if depth_px > 3.5:
                                deep_defects += 1
            except cv2.error:
                pass

        # Tekil tane kriteri: yüksek doluluk (solidity) + derin girinti yok + makul alan
        is_single = (solidity > 0.91 and deep_defects == 0 and area <= 1.48 * med_area)
        if is_single:
            ys, xs = np.where(comp_mask > 0)
            cy, cx = int(np.mean(ys)), int(np.mean(xs))
            markers[cy, cx] = next_id
            next_id += 1
        else:
            # Temaslı/öbekli bileşende uyarlanabilir mesafeli zirveler + içbükeylik beklentisi
            expected_grains = max(2, int(round(area / med_area)))
            coords = peak_local_max(
                dist_smooth,
                min_distance=min_peak_dist,
                num_peaks=expected_grains + 1,
                labels=(comp_mask > 0)
            )
            if len(coords) == 0:
                ys, xs = np.where(comp_mask > 0)
                markers[int(np.mean(ys)), int(np.mean(xs))] = next_id
                next_id += 1
            else:
                for (r, c) in coords:
                    markers[r, c] = next_id
                    next_id += 1

    if markers.max() == 0:
        return np.zeros_like(fg, dtype=np.int32)

    return watershed(-dist_smooth, markers, mask=(fg > 0))


def visualize_labels(bgr: np.ndarray, seg: np.ndarray) -> np.ndarray:
    vis = bgr.copy()
    max_lbl = int(seg.max())
    rng = np.random.default_rng(123)
    colors = rng.integers(50, 255, size=(max_lbl + 1, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]

    overlay = colors[seg]
    mask = seg > 0
    vis[mask] = cv2.addWeighted(vis[mask], 0.45, overlay[mask], 0.55, 0)

    # Sınır çizgileri
    boundaries = ndi.generic_filter(seg, lambda x: len(set(x)) > 1, size=3)
    vis[boundaries] = [0, 255, 255]
    return vis


def main():
    test_root = Path("data/synthetic/test")
    out_dir = Path("reports/ara_rapor_1_ciktilari")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for mode in ["sparse", "touching", "clustered"]:
        img_paths = sorted(glob.glob(str(test_root / mode / "images" / "*.png")))
        std_errs, conc_errs = [], []

        for idx, img_p in enumerate(img_paths):
            stem = Path(img_p).stem
            json_p = test_root / mode / "annotations" / f"{stem}.json"
            with open(json_p, "r", encoding="utf-8") as f:
                gt_count = json.load(f)["total_objects"]

            bgr = cv2.imread(img_p)
            fg = extract_foreground_cielab(bgr)
            seg_std = standard_watershed(fg)
            seg_conc = concavity_guided_watershed(fg)

            pred_std = int(seg_std.max())
            pred_conc = int(seg_conc.max())

            std_errs.append(abs(pred_std - gt_count))
            conc_errs.append(abs(pred_conc - gt_count))

            if idx == 0:
                fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
                axes[0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                axes[0].set_title(f"1. Orijinal ({mode})\nGerçek Sayı: {gt_count}")

                axes[1].imshow(fg, cmap="gray")
                axes[1].set_title("2. CIELAB + Otsu Maske")

                axes[2].imshow(cv2.cvtColor(visualize_labels(bgr, seg_std), cv2.COLOR_BGR2RGB))
                axes[2].set_title(f"3. Standart Watershed\nTahmin: {pred_std} (Hata: {abs(pred_std - gt_count)})")

                axes[3].imshow(cv2.cvtColor(visualize_labels(bgr, seg_conc), cv2.COLOR_BGR2RGB))
                axes[3].set_title(f"4. İçbükeylik Watershed\nTahmin: {pred_conc} (Hata: {abs(pred_conc - gt_count)})")

                for ax in axes:
                    ax.axis("off")
                plt.tight_layout()
                plt.savefig(out_dir / f"h2_karsilastirma_{mode}.png", dpi=180)
                plt.close(fig)

        mae_std = float(np.mean(std_errs))
        mae_conc = float(np.mean(conc_errs))
        impr = ((mae_std - mae_conc) / mae_std * 100.0) if mae_std > 0 else 0.0
        rows.append([mode, len(img_paths), round(mae_std, 2), round(mae_conc, 2), round(impr, 1)])
        print(f"{mode:10s} | Standart MAE: {mae_std:6.2f} | İçbükeylik MAE: {mae_conc:6.2f} | İyileşme: %{impr:.1f}")

    csv_path = out_dir / "h2_watershed_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["senaryo", "kare_sayisi", "standart_watershed_MAE", "icbukeylik_watershed_MAE", "hata_azalimi_yuzde"])
        writer.writerows(rows)

    print(f"\nRapor tablosu ve karşılaştırma görselleri kaydedildi: {out_dir}")


if __name__ == "__main__":
    main()

