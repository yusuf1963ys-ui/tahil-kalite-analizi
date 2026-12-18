import csv
import inspect
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_ablation import (
    MobileNetV3Grain,
    build_closed_set_crops,
    crop_to_tensor,
    extract_centered_crop,
)
from quality_grading import analyze_frame, assign_batch_grade


def softmax_np(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def l2_normalize_np(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


class GrainCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: np.ndarray, batch_size: int = 16):
        self.batches = [
            {input_name: np.ascontiguousarray(samples[i : i + batch_size], dtype=np.float32)}
            for i in range(0, len(samples), batch_size)
        ]
        self._iter = iter(self.batches)

    def get_next(self):
        return next(self._iter, None)

    def rewind(self):
        self._iter = iter(self.batches)


def run_ort_batched(session: ort.InferenceSession, arr: np.ndarray, batch_size: int = 128):
    if len(arr) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 576), dtype=np.float32)
    in_name = session.get_inputs()[0].name
    probs_all, feats_all = [], []
    for i in range(0, len(arr), batch_size):
        xb = np.ascontiguousarray(arr[i : i + batch_size], dtype=np.float32)
        logits, feat = session.run(None, {in_name: xb})
        probs_all.append(softmax_np(logits))
        feats_all.append(l2_normalize_np(feat))
    return np.vstack(probs_all), np.vstack(feats_all)


def benchmark_ort_cpu(session: ort.InferenceSession, dummy_np: np.ndarray, warmup: int = 5, runs: int = 25):
    in_name = session.get_inputs()[0].name
    for _ in range(warmup):
        session.run(None, {in_name: dummy_np})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {in_name: dummy_np})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times)), float(np.percentile(times, 95))


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    root = Path(__file__).resolve().parents[1]
    synth_dir = root / "data" / "synthetic"
    out_dir = root / "reports" / "ara_rapor_2_ciktilari"
    out_dir.mkdir(parents=True, exist_ok=True)

    pt_path = out_dir / "mobilenetv3_grain.pt"
    assert pt_path.exists(), f"Ağırlık dosyası bulunamadı: {pt_path}"

    with open(out_dir / "h2_best_params.json", "r", encoding="utf-8") as f:
        h2_params = json.load(f)

    print("1/5: PyTorch MobileNetV3-Small yükleniyor ve ONNX (float32) dışa aktarılıyor...")
    model_cpu = MobileNetV3Grain(num_classes=3)
    try:
        state = torch.load(pt_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(pt_path, map_location="cpu")
    model_cpu.load_state_dict(state)
    model_cpu.eval()

    fp32_onnx = out_dir / "mobilenetv3_grain_fp32.onnx"
    prep_onnx = out_dir / "mobilenetv3_grain_prep.onnx"
    int8_onnx = out_dir / "mobilenetv3_grain_int8.onnx"

    dummy_export = torch.randn(1, 3, 64, 64)
    export_kwargs = dict(
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits", "feat"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "feat": {0: "batch"}},
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model_cpu, dummy_export, str(fp32_onnx), **export_kwargs)

    print("2/5: Doğrulama kırpmaları yükleniyor ve seçici INT8 adayları değerlendiriliyor...")
    va_crops, va_labels = build_closed_set_crops(synth_dir / "val")
    va_arr = np.stack([crop_to_tensor(c) for c in va_crops], axis=0).astype(np.float32)

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_fp32 = ort.InferenceSession(str(fp32_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    fp32_probs, fp32_feats = run_ort_batched(sess_fp32, va_arr)
    fp32_preds = fp32_probs.argmax(axis=1)
    fp32_acc = 100.0 * float(np.mean(fp32_preds == va_labels))

    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        quant_pre_process(str(fp32_onnx), str(prep_onnx), skip_symbolic_shape=False)
        model_for_q = prep_onnx
    except Exception:
        model_for_q = fp32_onnx

    # ONNX grafiğindeki depthwise (group > 1), Squeeze-Excitation ve uç katmanları tespit et
    m_onnx = onnx.load(str(model_for_q))
    conv_nodes, dw_nodes, gemm_nodes = [], [], []
    for node in m_onnx.graph.node:
        if node.op_type == "Conv" and node.name:
            conv_nodes.append(node.name)
            for attr in node.attribute:
                if attr.name == "group" and attr.i > 1:
                    dw_nodes.append(node.name)
        elif node.op_type in ("Gemm", "MatMul") and node.name:
            gemm_nodes.append(node.name)

    first_conv = [conv_nodes[0]] if conv_nodes else []
    last_gemm = [gemm_nodes[-1]] if gemm_nodes else []
    se_nodes = [n for n in conv_nodes if ("fc1" in n or "fc2" in n)]

    cal_idx = np.linspace(0, len(va_arr) - 1, min(192, len(va_arr)), dtype=int)
    cal_samples = va_arr[cal_idx]
    dummy_65_torch = torch.randn(65, 3, 64, 64)
    dummy_65_np = dummy_65_torch.numpy().astype(np.float32)

    candidates = [
        ("Static_QDQ_ConvGemm", "static", list(dict.fromkeys(first_conv + last_gemm))),
        ("Static_QDQ_PW_Only", "static", list(dict.fromkeys(dw_nodes + first_conv + last_gemm))),
        ("Static_QDQ_PW_NoSE", "static", list(dict.fromkeys(dw_nodes + se_nodes + first_conv + last_gemm))),
        ("Dynamic_Gemm_Only", "dynamic", []),
    ]

    eval_results = []
    for cname, mode, excl in candidates:
        tmp_path = out_dir / f"tmp_{cname}.onnx"
        try:
            if mode == "static":
                cal_reader = GrainCalibrationReader("input", cal_samples, batch_size=16)
                quantize_static(
                    model_input=str(model_for_q),
                    model_output=str(tmp_path),
                    calibration_data_reader=cal_reader,
                    quant_format=QuantFormat.QDQ,
                    calibrate_method=CalibrationMethod.MinMax,
                    op_types_to_quantize=["Conv", "Gemm", "MatMul"],
                    nodes_to_exclude=excl,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    reduce_range=False,
                    extra_options={"WeightSymmetric": True, "ActivationSymmetric": False},
                )
            else:
                quantize_dynamic(
                    model_input=str(fp32_onnx),
                    model_output=str(tmp_path),
                    op_types_to_quantize=["MatMul", "Gemm"],
                    weight_type=QuantType.QUInt8,
                )

            s_tmp = ort.InferenceSession(str(tmp_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
            p_tmp, _ = run_ort_batched(s_tmp, va_arr)
            pred_tmp = p_tmp.argmax(axis=1)
            acc_tmp = 100.0 * float(np.mean(pred_tmp == va_labels))
            agr_tmp = 100.0 * float(np.mean(pred_tmp == fp32_preds))
            ms_tmp, _ = benchmark_ort_cpu(s_tmp, dummy_65_np, warmup=2, runs=8)
            mb_tmp = tmp_path.stat().st_size / (1024 * 1024)
            print(
                f"  Aday {cname:21s} | Boyut: {mb_tmp:4.2f} MB | CPU: {ms_tmp:5.1f} ms | "
                f"Val Doğr.: %{acc_tmp:5.2f} | FP32 Uyum: %{agr_tmp:5.2f}"
            )
            eval_results.append((cname, tmp_path, mb_tmp, ms_tmp, acc_tmp, agr_tmp))
        except Exception as e:
            print(f"  Aday {cname:21s} atlandı ({e})")

    assert eval_results, "Hiçbir INT8 adayı oluşturulamadı!"
    valid_cands = [r for r in eval_results if r[4] >= fp32_acc - 3.0 and r[5] >= 94.0]
    if valid_cands:
        best = min(valid_cands, key=lambda r: (round(r[2], 2), r[3]))
    else:
        best = max(eval_results, key=lambda r: r[4])

    quant_mode = best[0]
    shutil.copyfile(best[1], int8_onnx)
    for _, tp, *_ in eval_results:
        if tp.exists():
            tp.unlink()
    if prep_onnx.exists():
        prep_onnx.unlink()

    size_pt = pt_path.stat().st_size / (1024 * 1024)
    size_fp32 = fp32_onnx.stat().st_size / (1024 * 1024)
    size_int8 = int8_onnx.stat().st_size / (1024 * 1024)
    size_red_pct = (1.0 - size_int8 / size_fp32) * 100.0

    print(f"\n  Seçilen INT8 yöntemi: {quant_mode}")
    print(f"  Boyutlar -> PyTorch .pt: {size_pt:.2f} MB | ONNX FP32: {size_fp32:.2f} MB | ONNX INT8: {size_int8:.2f} MB (Küçülme: %{size_red_pct:.1f})")

    print("3/5: CPU çıkarım gecikmesi ölçülüyor (65 kırpma / kare, 25 tekrar)...")
    sess_int8 = ort.InferenceSession(str(int8_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        for _ in range(5):
            _ = model_cpu(dummy_65_torch)
        pt_times = []
        for _ in range(25):
            t0 = time.perf_counter()
            _ = model_cpu(dummy_65_torch)
            pt_times.append((time.perf_counter() - t0) * 1000.0)
    pt_mean, pt_p95 = float(np.mean(pt_times)), float(np.percentile(pt_times, 95))
    fp32_mean, fp32_p95 = benchmark_ort_cpu(sess_fp32, dummy_65_np)
    int8_mean, int8_p95 = benchmark_ort_cpu(sess_int8, dummy_65_np)

    print("4/5: 991 doğrulama kırpmasında doğruluk ve float32–int8 karar uyumu ölçülüyor...")
    with torch.no_grad():
        pt_preds = []
        for i in range(0, len(va_arr), 128):
            lg, _ = model_cpu(torch.from_numpy(va_arr[i : i + 128]))
            pt_preds.append(lg.argmax(1).numpy())
        pt_preds = np.concatenate(pt_preds)

    int8_probs, int8_feats = run_ort_batched(sess_int8, va_arr)
    int8_preds = int8_probs.argmax(axis=1)

    pt_acc = 100.0 * float(np.mean(pt_preds == va_labels))
    int8_acc = 100.0 * float(np.mean(int8_preds == va_labels))
    crop_agree = 100.0 * float(np.mean(fp32_preds == int8_preds))
    mean_prob_diff = float(np.mean(np.abs(fp32_probs - int8_probs)))
    mean_cos_sim = float(np.mean(np.sum(fp32_feats * int8_feats, axis=1)))

    def build_open_set_ref(feats_v):
        cents = []
        for c in range(3):
            cm = feats_v[va_labels == c].mean(axis=0)
            cents.append(cm / (np.linalg.norm(cm) + 1e-8))
        cents = np.stack(cents, axis=0)
        cd = 1.0 - np.max(feats_v @ cents.T, axis=1)
        thr = float(np.percentile(cd, 96.5))
        med = float(np.median(cd))
        mad = max(0.02, float(np.median(np.abs(cd - med))))
        return cents, thr, med, mad

    c_fp32, thr_fp32, med_fp32, mad_fp32 = build_open_set_ref(fp32_feats)
    c_int8, thr_int8, med_int8, mad_int8 = build_open_set_ref(int8_feats)

    print("5/5: 45 test karesinde M3 parti sınıfı (Sınıf A/B/Ret) float32–int8 karar uyumu ölçülüyor...")
    batch_matches = []
    test_dir = synth_dir / "test"
    for mode in ["sparse", "touching", "clustered"]:
        for img_path in sorted((test_dir / mode / "images").glob("*.png")):
            bgr = cv2.imread(str(img_path))
            seg, obj_feats, _, _ = analyze_frame(bgr, h2_params)
            if not obj_feats:
                batch_matches.append(1)
                continue
            crops_arr = np.stack(
                [crop_to_tensor(extract_centered_crop(bgr, seg == o["id"], 64)) for o in obj_feats],
                axis=0,
            ).astype(np.float32)

            def decide_grade(sess, cents, thr, med, mad):
                pr, ft = run_ort_batched(sess, crops_arr)
                cd = 1.0 - np.max(ft @ cents.T, axis=1)
                cls_list = []
                for idx_o, o in enumerate(obj_feats):
                    _, p_brk, p_stn = pr[idx_o]
                    d_deep = float(cd[idx_o])
                    z_deep = max(0.0, (d_deep - med) / (1.4826 * mad))
                    hyb = 0.60 * z_deep + 0.40 * o["anomaly_score"]
                    if hyb >= 3.10 or (d_deep >= thr * 1.10 and o["delta_e"] >= 14.0):
                        cls_list.append(4)
                    elif p_brk >= 0.55 or (p_brk >= 0.35 and o["area_ratio"] < 0.68):
                        cls_list.append(2)
                    elif p_stn >= 0.55 or (p_stn >= 0.35 and o["delta_e"] >= 10.0):
                        cls_list.append(3)
                    else:
                        cls_list.append(1)
                n_tot = max(1, len(cls_list))
                return assign_batch_grade(
                    100.0 * sum(c == 2 for c in cls_list) / n_tot,
                    100.0 * sum(c == 3 for c in cls_list) / n_tot,
                    100.0 * sum(c == 4 for c in cls_list) / n_tot,
                )

            g_fp32 = decide_grade(sess_fp32, c_fp32, thr_fp32, med_fp32, mad_fp32)
            g_int8 = decide_grade(sess_int8, c_int8, thr_int8, med_int8, mad_int8)
            batch_matches.append(int(g_fp32 == g_int8))

    batch_agree = 100.0 * float(np.mean(batch_matches))

    rows = [
        ["PyTorch_FP32", round(size_pt, 2), round(pt_mean, 1), round(pt_p95, 1), round(pt_acc, 2), 100.0, 100.0, "FP32"],
        ["ONNX_FP32", round(size_fp32, 2), round(fp32_mean, 1), round(fp32_p95, 1), round(fp32_acc, 2), 100.0, 100.0, "FP32"],
        ["ONNX_INT8", round(size_int8, 2), round(int8_mean, 1), round(int8_p95, 1), round(int8_acc, 2), round(crop_agree, 2), round(batch_agree, 2), quant_mode],
    ]

    print("\n--- H4 ONNX & INT8 NİCEMLEME SONUÇLARI (CPU) ---")
    for r in rows:
        print(
            f"{r[0]:13s} | Boyut: {r[1]:5.2f} MB | CPU Ort: {r[2]:5.1f} ms (p95: {r[3]:5.1f}) | "
            f"Val Doğr.: %{r[4]:5.2f} | Kırpma Uyum: %{r[5]:6.2f} | Parti Uyum: %{r[6]:6.2f} | Mod: {r[7]}"
        )
    print(f"FP32–INT8 Ort. Olasılık Farkı: {mean_prob_diff:.4f} | Gömme Kosinüs Benzerliği: {mean_cos_sim:.4f}")

    with open(out_dir / "h4_onnx_quantization_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "format", "boyut_MB", "cpu_65_kirpma_ort_ms", "cpu_65_kirpma_p95_ms",
            "val_3sinif_dogruluk_yuzde", "fp32_kirpma_karar_uyumu_yuzde", "fp32_parti_karar_uyumu_yuzde", "nicemleme_modu"
        ])
        w.writerows(rows)

    labels_x = ["PyTorch FP32", "ONNX FP32", "ONNX INT8"]
    colors = ["#64748B", "#3B82F6", "#10B981"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))

    b0 = axes[0].bar(labels_x, [r[2] for r in rows], width=0.5, color=colors)
    axes[0].set_title("CPU Çıkarım Gecikmesi (65 Kırpma / Kare)", fontsize=11)
    axes[0].set_ylabel("Süre (ms)")
    axes[0].set_ylim(0, max(r[2] for r in rows) * 1.22)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(b0, [r[2] for r in rows]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + max(r[2] for r in rows) * 0.03, f"{val:.1f} ms", ha="center", va="bottom", fontsize=9)

    b1 = axes[1].bar(labels_x, [r[1] for r in rows], width=0.5, color=colors)
    axes[1].set_title(f"Model Boyutu (INT8 Uyum: %{crop_agree:.1f} / Parti: %{batch_agree:.1f})", fontsize=10.5)
    axes[1].set_ylabel("Boyut (MB)")
    axes[1].set_ylim(0, max(r[1] for r in rows) * 1.22)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(b1, [r[1] for r in rows]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + max(r[1] for r in rows) * 0.03, f"{val:.2f} MB", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_dir / "h4_onnx_karsilastirma.png", dpi=180)
    plt.close(fig)
    print(f"\nH4 çıktıları kaydedildi: {out_dir}")


if __name__ == "__main__":
    main()
