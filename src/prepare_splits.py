import csv
import glob
import random
import shutil
from pathlib import Path

RANDOM_SEED = 42
RAW_DIR = Path("data/raw/rice_single")
SPLIT_DIR = Path("data/raw/rice_splits")
MAX_PER_CLASS = 3000  # Hızlı çalışma için çeşit başına 3000 örnek (tümü için None yap)
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def main():
    rng = random.Random(RANDOM_SEED)
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Klasör bulunamadı: {RAW_DIR}")

    classes = sorted([d.name for d in RAW_DIR.iterdir() if d.is_dir()])
    if not classes:
        raise RuntimeError(f"{RAW_DIR} altında çeşit klasörleri (Arborio, Basmati vb.) bulunamadı.")

    summary_rows = []
    for cls_name in classes:
        files = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            files.extend(glob.glob(str(RAW_DIR / cls_name / ext)))
        files = sorted(files)
        rng.shuffle(files)

        if MAX_PER_CLASS is not None:
            files = files[:MAX_PER_CLASS]

        n_total = len(files)
        n_train = int(n_total * RATIOS["train"])
        n_val = int(n_total * RATIOS["val"])

        splits = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }

        for split_name, split_files in splits.items():
            dst_dir = SPLIT_DIR / split_name / cls_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src_file in split_files:
                shutil.copy2(src_file, dst_dir / Path(src_file).name)

        summary_rows.append([
            cls_name, n_total, len(splits["train"]), len(splits["val"]), len(splits["test"])
        ])
        print(f"{cls_name}: toplam={n_total} -> train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")

    csv_path = SPLIT_DIR / "split_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variety", "total", "train_70", "val_15", "test_15"])
        writer.writerows(summary_rows)

    print(f"\nHavuz ayrımı tamamlandı. Özet tablo: {csv_path}")


if __name__ == "__main__":
    main()
