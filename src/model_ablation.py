import csv
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_h2 import concavity_guided_watershed_calibrated
from quality_grading import (
    analyze_frame,
    assign_batch_grade,
    compute_auroc,
    load_gt_objects,
)
from segmentation_baseline import extract_foreground_cielab


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def extract_centered_crop(bgr: np.ndarray, mask: np.ndarray, out_size: int = 64) -> np.ndarray:
    """Tane boyut oranını koruyan, arka planı bastırılmış 64x64 merkezli kırpma."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = y1 - y0, x1 - x0

    patch_bgr = bgr[y0:y1, x0:x1].copy()
    patch_mask = mask[y0:y1, x0:x1]
    patch_bgr[~patch_mask] = (patch_bgr[~patch_mask] * 0.10).astype(np.uint8)
    patch_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)

    if max(h, w) > out_size:
        scale = out_size / float(max(h, w))
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        patch_rgb = cv2.resize(patch_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        h, w = nh, nw

    canvas = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    cy = (out_size - h) // 2
    cx = (out_size - w) // 2
    canvas[cy : cy + h, cx : cx + w] = patch_rgb
    return canvas


def crop_to_tensor(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


class GrainCropDataset(Dataset):
    def __init__(self, crops, labels, augment: bool = False):
        self.crops = crops
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, idx):
        img = self.crops[idx]
        if self.augment:
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1, :])
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(img[::-1, :, :])
            k = np.random.randint(0, 4)
            if k:
                img = np.ascontiguousarray(np.rot90(img, k))
        return torch.from_numpy(crop_to_tensor(img)), torch.tensor(self.labels[idx], dtype=torch.long)


def build_closed_set_crops(split_dir: Path):
    """Eğitim/doğrulama için YALNIZCA Sınıf 1, 2, 3 kırpmalarını çıkarır (Sınıf 4 hariç)."""
    crops, labels = [], []
    for mode in ["sparse", "touching", "clustered"]:
        mode_dir = split_dir / mode
        for img_path in sorted((mode_dir / "images").glob("*.png")):
            bgr = cv2.imread(str(img_path))
            inst = cv2.imread(str(mode_dir / "instance_masks" / f"{img_path.stem}.png"), cv2.IMREAD_UNCHANGED)
            sem = cv2.imread(str(mode_dir / "semantic_masks" / f"{img_path.stem}.png"), cv2.IMREAD_UNCHANGED)
            if bgr is None or inst is None or sem is None:
                continue
            for iid in np.unique(inst):
                if iid <= 0:
                    continue
                m = inst == iid
                if int(np.sum(m)) < 40:
                    continue
                vals, cnts = np.unique(sem[m], return_counts=True)
                valid = [(int(v), int(c)) for v, c in zip(vals, cnts) if v > 0]
                if not valid:
                    continue
                cls_id = max(valid, key=lambda x: x[1])[0]
                if cls_id in (1, 2, 3):  # Açık küme: yabancı madde (4) eğitime girmez
                    crops.append(extract_centered_crop(bgr, m, 64))
                    labels.append(cls_id - 1)  # 0: Sağlam, 1: Kırık, 2: Lekeli
    return crops, np.asarray(labels, dtype=np.int64)


class MobileNetV3Grain(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        try:
            backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        except Exception:
            print("Uyarı: Ön-eğitimli ağırlık indirilemedi, sıfırdan başlatılıyor.")
            backbone = models.mobilenet_v3_small(weights=None)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        in_f = backbone.classifier[0].in_features
        self.head = nn.Sequential(
            nn.Linear(in_f, 256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        feat = torch.flatten(self.avgpool(self.features(x)), 1)
        logits = self.head(feat)
        return logits, feat


@torch.no_grad()
def predict_crops(model, crops, device, batch_size: int = 128):
    if not crops:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 576), dtype=np.float32)
    arr = np.stack([crop_to_tensor(c) for c in crops], axis=0)
    probs_all, feats_all = [], []
    for i in range(0, len(arr), batch_size):
        xb = torch.from_numpy(arr[i : i + batch_size]).to(device)
        logits, feat = model(xb)
        probs_all.append(F.softmax(logits, dim=1).cpu().numpy())
        feats_all.append(F.normalize(feat, dim=1).cpu().numpy())
    return np.vstack(probs_all), np.vstack(feats_all)


def compute_metrics_block(records):
    cnt_e = [r["cnt_err"] for r in records]
    brk_e = [r["brk_err"] for r in records]
    stn_e = [r["stn_err"] for r in records]
    g_hit = [r["grade_hit"] for r in records]
    t_ms = [r["time_ms"] for r in records]

    yt = np.concatenate([r["y_true_f"] for r in records])
    ys = np.concatenate([r["y_score_f"] for r in records])
    yp = np.concatenate([r["y_pred_f"] for r in records])
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    auroc = compute_auroc(yt, ys)

    return {
        "sayim_MAE": round(float(np.mean(cnt_e)), 2),
        "kirik_MAE": round(float(np.mean(brk_e)), 2),
        "leke_MAE": round(float(np.mean(stn_e)), 2),
        "yabanci_F1": round(f1, 3),
        "yabanci_AUROC": round(auroc, 3),
        "parti_dogruluk": round(100.0 * float(np.mean(g_hit)), 1),
        "sure_ms": round(float(np.mean(t_ms)), 1),
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Çalışma cihazı: {device}")

    root = Path(__file__).resolve().parents[1]
    synth_dir = root / "data" / "synthetic"
    out_dir = root / "reports" / "ara_rapor_2_ciktilari"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "h2_best_params.json", "r", encoding="utf-8") as f:
        h2_params = json.load(f)

    print("1/4: Kapalı küme (Sağlam/Kırık/Lekeli) tane kırpmaları hazırlanıyor...")
    tr_crops, tr_labels = build_closed_set_crops(synth_dir / "train")
    va_crops, va_labels = build_closed_set_crops(synth_dir / "val")
    print(f"  Train kırpma: {len(tr_crops)} {np.bincount(tr_labels).tolist()} | Val kırpma: {len(va_crops)} {np.bincount(va_labels).tolist()}")

    cls_counts = np.bincount(tr_labels).astype(np.float32)
    cls_weights = torch.tensor(cls_counts.sum() / (3.0 * np.maximum(cls_counts, 1.0)), dtype=torch.float32, device=device)

    tr_loader = DataLoader(GrainCropDataset(tr_crops, tr_labels, augment=True), batch_size=128, shuffle=True, num_workers=2)
    va_loader = DataLoader(GrainCropDataset(va_crops, va_labels, augment=False), batch_size=128, shuffle=False, num_workers=2)

    model = MobileNetV3Grain(num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 12
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=cls_weights)

    print("2/4: MobileNetV3-Small eğitiliyor (12 epoch)...")
    best_val_acc = 0.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits, _ = model(xb)
                correct += int((logits.argmax(1) == yb).sum().item())
                total += int(yb.size(0))
        val_acc = correct / max(1, total)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 4, 8, 12):
            print(f"  Epoch {ep:2d}/{epochs} | Val Doğruluk (3-sınıf): %{val_acc*100:.2f}")

    model.load_state_dict(best_state)
    model.eval()
    torch.save(best_state, out_dir / "mobilenetv3_grain.pt")
    print(f"  En iyi Val 3-sınıf doğruluk: %{best_val_acc*100:.2f}")

    # Açık küme sınıf merkezlerini YALNIZCA val bilinen sınıflardan (1, 2, 3) hesapla
    _, val_feats = predict_crops(model, va_crops, device)
    centroids = []
    for c in range(3):
        c_mean = val_feats[va_labels == c].mean(axis=0)
        centroids.append(c_mean / (np.linalg.norm(c_mean) + 1e-8))
    centroids = np.stack(centroids, axis=0)  # (3, 576)

    val_cos_dist = 1.0 - np.max(val_feats @ centroids.T, axis=1)
    deep_thr = float(np.percentile(val_cos_dist, 96.5))
    deep_med = float(np.median(val_cos_dist))
    deep_mad = max(0.02, float(np.median(np.abs(val_cos_dist - deep_med))))
    print(f"  Val açık-küme derin uzaklık eşiği (96.5p): {deep_thr:.4f}")

    print("3/4: Bağımsız test kümesinde (45 kare) M1 / M2 / M3 ablasyonu çalışıyor...")
    m1_recs, m2_recs, m3_recs = [], [], []
    mode_buckets = {k: {m: [] for m in ["sparse", "touching", "clustered"]} for k in ("M1", "M2", "M3")}

    for mode in ["sparse", "touching", "clustered"]:
        mode_dir = synth_dir / "test" / mode
        for img_path in sorted((mode_dir / "images").glob("*.png")):
            bgr = cv2.imread(str(img_path))
            _, sem_gt, gt_counts, gt_grade = load_gt_objects(mode_dir, img_path.stem)
            gt_total = sum(gt_counts.values())

            # --- M1: Klasik Hat ---
            seg, obj_feats, m1_grade, m1_ms = analyze_frame(bgr, h2_params)
            pred_total = len(obj_feats)

            y_true_f = []
            m1_scores, m1_preds = [], []
            crops = []
            for o in obj_feats:
                m = seg == o["id"]
                sem_vals = sem_gt[m] if sem_gt is not None else np.array([])
                is_f = int(sem_vals.size > 0 and np.mean(sem_vals == 4) >= 0.35)
                y_true_f.append(is_f)
                m1_scores.append(o["anomaly_score"])
                m1_preds.append(int(o["pred_class"] == 4))
                crops.append(extract_centered_crop(bgr, m, 64))

            y_true_f = np.asarray(y_true_f, dtype=np.int32)
            m1_rec = {
                "cnt_err": abs(pred_total - gt_total),
                "brk_err": abs(sum(1 for o in obj_feats if o["pred_class"] == 2) - gt_counts[2]),
                "stn_err": abs(sum(1 for o in obj_feats if o["pred_class"] == 3) - gt_counts[3]),
                "grade_hit": int(m1_grade == gt_grade),
                "time_ms": m1_ms,
                "y_true_f": y_true_f,
                "y_score_f": np.asarray(m1_scores, dtype=np.float64),
                "y_pred_f": np.asarray(m1_preds, dtype=np.int32),
            }
            m1_recs.append(m1_rec)
            mode_buckets["M1"][mode].append(m1_rec)

            # --- M2: Hafif Derin Öğrenme (MobileNetV3-Small) ---
            t_dl0 = time.perf_counter()
            probs, feats = predict_crops(model, crops, device)
            dl_ms = (time.perf_counter() - t_dl0) * 1000.0

            cos_dists = 1.0 - np.max(feats @ centroids.T, axis=1) if len(feats) else np.array([])
            m2_classes = []
            m3_classes = []
            m3_scores = []

            for i, o in enumerate(obj_feats):
                p_intact, p_broken, p_stained = probs[i]
                d_deep = float(cos_dists[i])
                z_deep = max(0.0, (d_deep - deep_med) / (1.4826 * deep_mad))

                # M2 kararı (saf derin öğrenme)
                if d_deep >= deep_thr:
                    c2 = 4
                else:
                    c2 = int(np.argmax(probs[i])) + 1
                m2_classes.append(c2)

                # M3 kararı (hibrit füzyon: derin gömme + CIELAB ΔE + medyan alan)
                hybrid_anom = 0.60 * z_deep + 0.40 * o["anomaly_score"]
                m3_scores.append(hybrid_anom)
                if hybrid_anom >= 3.10 or (d_deep >= deep_thr * 1.10 and o["delta_e"] >= 14.0):
                    c3 = 4
                elif p_broken >= 0.55 or (p_broken >= 0.35 and o["area_ratio"] < 0.68):
                    c3 = 2
                elif p_stained >= 0.55 or (p_stained >= 0.35 and o["delta_e"] >= 10.0):
                    c3 = 3
                else:
                    c3 = 1
                m3_classes.append(c3)

            tot_n = max(1, len(obj_feats))
            m2_grade = assign_batch_grade(
                100.0 * sum(c == 2 for c in m2_classes) / tot_n,
                100.0 * sum(c == 3 for c in m2_classes) / tot_n,
                100.0 * sum(c == 4 for c in m2_classes) / tot_n,
            )
            m3_grade = assign_batch_grade(
                100.0 * sum(c == 2 for c in m3_classes) / tot_n,
                100.0 * sum(c == 3 for c in m3_classes) / tot_n,
                100.0 * sum(c == 4 for c in m3_classes) / tot_n,
            )

            m2_rec = {
                "cnt_err": abs(pred_total - gt_total),
                "brk_err": abs(sum(c == 2 for c in m2_classes) - gt_counts[2]),
                "stn_err": abs(sum(c == 3 for c in m2_classes) - gt_counts[3]),
                "grade_hit": int(m2_grade == gt_grade),
                "time_ms": m1_ms + dl_ms,
                "y_true_f": y_true_f,
                "y_score_f": cos_dists.astype(np.float64),
                "y_pred_f": np.asarray([int(c == 4) for c in m2_classes], dtype=np.int32),
            }
            m3_rec = {
                "cnt_err": abs(pred_total - gt_total),
                "brk_err": abs(sum(c == 2 for c in m3_classes) - gt_counts[2]),
                "stn_err": abs(sum(c == 3 for c in m3_classes) - gt_counts[3]),
                "grade_hit": int(m3_grade == gt_grade),
                "time_ms": m1_ms + dl_ms,
                "y_true_f": y_true_f,
                "y_score_f": np.asarray(m3_scores, dtype=np.float64),
                "y_pred_f": np.asarray([int(c == 4) for c in m3_classes], dtype=np.int32),
            }
            m2_recs.append(m2_rec)
            m3_recs.append(m3_rec)
            mode_buckets["M2"][mode].append(m2_rec)
            mode_buckets["M3"][mode].append(m3_rec)

    # Standart CPU üzerinde MobileNetV3-Small tek kare (65 kırpma) çıkarım gecikmesi ölçümü (H4 ön ölçüm)
    model_cpu = model.to("cpu").eval()
    dummy_65 = torch.randn(65, 3, 64, 64)
    with torch.no_grad():
        _ = model_cpu(dummy_65)
        t_cpu = []
        for _ in range(10):
            tc0 = time.perf_counter()
            _ = model_cpu(dummy_65)
            t_cpu.append((time.perf_counter() - tc0) * 1000.0)
    dl_cpu_ms = round(float(np.mean(t_cpu)), 1)

    print("\n4/4: M1 / M2 / M3 ABLASYON SONUÇLARI (45 TEST KARESİ)")
    rows = []
    for name, recs in [("M1_Klasik", m1_recs), ("M2_MobileNetV3", m2_recs), ("M3_Hibrit", m3_recs)]:
        m = compute_metrics_block(recs)
        rows.append([
            name, m["sayim_MAE"], m["kirik_MAE"], m["leke_MAE"],
            m["yabanci_F1"], m["yabanci_AUROC"], m["parti_dogruluk"],
            m["sure_ms"], dl_cpu_ms if name != "M1_Klasik" else 0.0
        ])
        print(
            f"{name:15s} | Kırık MAE: {m['kirik_MAE']:5.2f} | Leke MAE: {m['leke_MAE']:5.2f} | "
            f"Yabancı F1: {m['yabanci_F1']:.3f} | AUROC: {m['yabanci_AUROC']:.3f} | "
            f"Parti Doğr.: %{m['parti_dogruluk']:5.1f}"
        )
    print(f"\nH4 Ön Ölçüm — MobileNetV3-Small (65 kırpma, float32 CPU): {dl_cpu_ms:.1f} ms/kare")

    with open(out_dir / "h3_ablation_m1_m2_m3.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "sayim_MAE", "kirik_MAE", "leke_MAE",
            "yabanci_F1", "yabanci_AUROC", "parti_sinif_dogruluk_yuzde",
            "gpu_karma_sure_ms", "dl_cpu_float32_ms"
        ])
        w.writerows(rows)

    # Karşılaştırma grafiği
    labels_x = ["M1 (Klasik)", "M2 (MobileNetV3)", "M3 (Hibrit)"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    axes[0].bar(labels_x, [r[2] for r in rows], width=0.45, label="Kırık MAE", color="#F59E0B")
    axes[0].bar(labels_x, [r[3] for r in rows], width=0.45, bottom=[r[2] for r in rows], label="Leke MAE", color="#8B5CF6")
    axes[0].set_title("Kusur Sayım Hatası (Düşük Daha İyi)")
    axes[0].set_ylabel("Toplam MAE")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(np.arange(3), [r[4] for r in rows], width=0.35, label="Yabancı F1", color="#EF4444")
    axes[1].bar(np.arange(3) + 0.36, [r[5] for r in rows], width=0.35, label="Yabancı AUROC", color="#3B82F6")
    axes[1].set_xticks(np.arange(3) + 0.18)
    axes[1].set_xticklabels(labels_x)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title("Açık Küme Yabancı Madde Tespiti")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    axes[2].bar(labels_x, [r[6] for r in rows], width=0.45, color="#10B981")
    axes[2].set_ylim(0, 105)
    axes[2].set_title("Parti Sınıfı Doğruluğu (%)")
    axes[2].set_ylabel("Doğruluk (%)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_dir / "h3_m1_m2_m3_ablasyon.png", dpi=180)
    plt.close(fig)
    print(f"Ablasyon tablosu, grafik ve ağırlıklar kaydedildi: {out_dir}")


if __name__ == "__main__":
    main()
