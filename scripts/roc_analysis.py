import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split

FEATURES_CSV = Path("data/features.csv")
OUT_JSON = Path("data/roc_summary.json")
OUT_ROC_ALL = Path("data/roc_all_blur.png")
OUT_ROC_SURF = Path("data/roc_by_surface.png")
OUT_ROC_DIMS = Path("data/roc_all_dimensions.png")
SURFACES = ["ahsap", "baskili", "duz_yuzey", "kumas"]
BLUR_METRICS = [
    ("laplacian", "Laplacian (CV_64F)"),
    ("laplacian_denoise", "Laplacian (3x3 Gauss)"),
    ("tenengrad", "Tenengrad (Sobel)"),
    ("fft_ratio", "FFT Yüksek Frekans Oranı"),
]


def load_rows() -> list[dict]:
    with FEATURES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    float_cols = [
        "laplacian", "laplacian_denoise", "tenengrad", "fft_ratio",
        "median_brightness", "dark_clipped_ratio", "bright_clipped_ratio",
        "area_ratio", "min_margin_ratio",
    ]
    for r in rows:
        for c in float_cols:
            r[c] = float(r[c])
        r["marker_found"] = int(r["marker_found"])
    return rows


def pick_threshold_at_tpr(y_true: np.ndarray, bad_scores: np.ndarray, target_tpr: float = 0.95) -> tuple[float, float, float, float]:
    """Duyarlılığın target_tpr'yi geçtiği en küçük FPR'lı eşiği seçer."""
    fpr, tpr, thresholds = roc_curve(y_true, bad_scores)
    roc_auc = float(auc(fpr, tpr))
    valid = np.where(tpr >= target_tpr)[0]
    idx = int(valid[0]) if len(valid) > 0 else int(np.argmax(tpr))
    return float(thresholds[idx]), float(tpr[idx]), float(fpr[idx]), roc_auc


def compute_surface_refs(train_rows: list[dict]) -> dict[str, dict[str, float]]:
    """SADECE 2/3 eğitim parçasındaki iyi fotoğraflardan yüzey referans medyanlarını çıkarır."""
    iyi = [r for r in train_rows if r["label"] == "iyi"]
    refs = {}
    for s in SURFACES:
        sub = [r for r in iyi if r["surface"] == s]
        refs[s] = {
            "lap_median": round(float(np.median([r["laplacian"] for r in sub])), 2),
            "fft_median": round(float(np.median([r["fft_ratio"] for r in sub])), 5),
            "med_brightness": round(float(np.median([r["median_brightness"] for r in sub])), 1),
        }
    return refs


def combo_blur_score(r: dict, refs: dict) -> float:
    """Yüzey-normalize Laplacian ve FFT oranının geometrik ortalaması (yüksek = daha net)."""
    ln = max(r["laplacian"] / refs[r["surface"]]["lap_median"], 1e-9)
    fn = max(r["fft_ratio"] / refs[r["surface"]]["fft_median"], 1e-9)
    return float(np.sqrt(ln * fn))


def exposure_bad_score(r: dict, refs: dict) -> float:
    """Yüzey referans parlaklığından sapma + kırpılan piksel oranı (yüksek = daha kötü pozlama)."""
    dev = abs(r["median_brightness"] - refs[r["surface"]]["med_brightness"]) / 128.0
    clip = r["dark_clipped_ratio"] + r["bright_clipped_ratio"]
    return float(dev + 2.0 * clip)


def framing_bad_score(r: dict) -> float:
    """ArUco yokluğu, kenara yakınlık ve aşırı yakınlık skoru (yüksek = daha kötü kadraj)."""
    if r["marker_found"] == 0:
        return 10.0
    return float(max(0.0, 0.05 - r["min_margin_ratio"]) * 10.0 + max(0.0, r["area_ratio"] - 0.14) * 10.0)


def plot_all_charts(all_clean: list[dict], refs: dict) -> dict:
    """Tüm küme bulanıklık, 4 yüzey kırılımı ve 3 boyutlu ROC grafiklerini 300 dpi çizer."""
    blur_all = [r for r in all_clean if r["label"] in ("iyi", "bulanik")]
    y_blur = np.array([1 if r["label"] == "bulanik" else 0 for r in blur_all])

    # 1) Tüm küme bulanıklık ROC grafiği
    plt.figure(figsize=(7, 5), dpi=300)
    all_blur_auc = {}
    for col, title in BLUR_METRICS:
        fpr, tpr, _ = roc_curve(y_blur, -np.array([r[col] for r in blur_all]))
        a = float(auc(fpr, tpr))
        all_blur_auc[col] = round(a, 4)
        plt.plot(fpr, tpr, linewidth=1.8, label=f"{title} (AUC = {a:.3f})")

    # Yüzey-normalize birleşik bulanıklık ölçütü
    fpr_c, tpr_c, _ = roc_curve(y_blur, -np.array([combo_blur_score(r, refs) for r in blur_all]))
    a_c = float(auc(fpr_c, tpr_c))
    all_blur_auc["combo_surface_norm"] = round(a_c, 4)
    plt.plot(fpr_c, tpr_c, linewidth=2.6, color="black", label=f"Birleşik Yüzey-Norm (AUC = {a_c:.3f})")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.35)
    plt.axhline(0.95, color="red", linestyle=":", alpha=0.6, label="Hedef Duyarlılık (%95)")
    plt.xlabel("Yanlış Pozitif Oranı (FPR — İyi Fotoğrafın Haksız Reddi)")
    plt.ylabel("Doğru Pozitif Oranı (TPR — Bulanık Yakalama)")
    plt.title(f"Bulanıklık Ölçütleri ROC Eğrisi — Tüm Küme (n = {len(blur_all)})")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_ROC_ALL, dpi=300)
    plt.close()

    # 2) 4 Yüzey kırılımı ROC grafiği (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=300)
    surface_aucs = {}
    surface_titles = {
        "ahsap": "Ahşap (Dokulu)",
        "baskili": "Baskılı (Dokulu)",
        "duz_yuzey": "Düz Yüzey (Dokusuz)",
        "kumas": "Kumaş (Dokulu)",
    }
    for ax, surf in zip(axes.flat, SURFACES):
        sub = [r for r in blur_all if r["surface"] == surf]
        ys = np.array([1 if r["label"] == "bulanik" else 0 for r in sub])
        surface_aucs[surf] = {}
        for col, title in BLUR_METRICS:
            fpr, tpr, _ = roc_curve(ys, -np.array([r[col] for r in sub]))
            s_auc = float(auc(fpr, tpr))
            surface_aucs[surf][col] = round(s_auc, 4)
            ax.plot(fpr, tpr, linewidth=1.8, label=f"{title.split()[0]} ({s_auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.35)
        ax.set_title(f"{surface_titles[surf]} (n={len(sub)})")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    plt.suptitle("Yüzey Tipine Göre Bulanıklık ROC Eğrileri", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_ROC_SURF, dpi=300)
    plt.close()

    # 3) Üç ana kalite boyutu (Bulanıklık, Pozlama, Kadraj) tek ROC grafiği
    poz_all = [r for r in all_clean if r["label"] in ("iyi", "pozlama")]
    y_poz = np.array([1 if r["label"] == "pozlama" else 0 for r in poz_all])
    fpr_p, tpr_p, _ = roc_curve(y_poz, np.array([exposure_bad_score(r, refs) for r in poz_all]))
    a_p = float(auc(fpr_p, tpr_p))

    kad_all = [r for r in all_clean if r["label"] in ("iyi", "kadraj")]
    y_kad = np.array([1 if r["label"] == "kadraj" else 0 for r in kad_all])
    fpr_k, tpr_k, _ = roc_curve(y_kad, np.array([framing_bad_score(r) for r in kad_all]))
    a_k = float(auc(fpr_k, tpr_k))

    plt.figure(figsize=(7, 5), dpi=300)
    plt.plot(fpr_c, tpr_c, linewidth=2.2, label=f"Bulanıklık — Birleşik Yüzey-Norm (AUC = {a_c:.3f})")
    plt.plot(fpr_p, tpr_p, linewidth=2.2, label=f"Pozlama — Kırpılma + Yüzey Sapması (AUC = {a_p:.3f})")
    plt.plot(fpr_k, tpr_k, linewidth=2.2, label=f"Kadraj — ArUco + Kenar/Alan (AUC = {a_k:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.35)
    plt.axhline(0.95, color="red", linestyle=":", alpha=0.6, label="Hedef Duyarlılık (%95)")
    plt.xlabel("Yanlış Pozitif Oranı (FPR)")
    plt.ylabel("Doğru Pozitif Oranı (TPR)")
    plt.title("Üç Kalite Boyutu İçin ROC Eğrileri (n = 295 Net Fotoğraf)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(OUT_ROC_DIMS, dpi=300)
    plt.close()

    return {
        "all_blur_auc": all_blur_auc,
        "surface_blur_auc": surface_aucs,
        "dimension_auc": {
            "blur_combo_norm": round(a_c, 4),
            "exposure_surface_norm": round(a_p, 4),
            "framing_aruco": round(a_k, 4),
        },
    }


def calibrate_and_validate(train_rows: list[dict], val_rows: list[dict], refs: dict) -> dict:
    """SADECE 2/3 eğitimde eşikleri seçer, 1/3 ayrılmış doğrulamada test eder."""
    blur_tr = [r for r in train_rows if r["label"] in ("iyi", "bulanik")]
    y_b_tr = np.array([1 if r["label"] == "bulanik" else 0 for r in blur_tr])
    neg_b_th, b_tpr, b_fpr, b_auc = pick_threshold_at_tpr(
        y_b_tr, -np.array([combo_blur_score(r, refs) for r in blur_tr]), target_tpr=0.95
    )
    min_combo_blur = round(-neg_b_th, 4)

    poz_tr = [r for r in train_rows if r["label"] in ("iyi", "pozlama")]
    y_p_tr = np.array([1 if r["label"] == "pozlama" else 0 for r in poz_tr])
    exp_th, p_tpr, p_fpr, p_auc = pick_threshold_at_tpr(
        y_p_tr, np.array([exposure_bad_score(r, refs) for r in poz_tr]), target_tpr=0.95
    )
    max_exp_score = round(exp_th, 4)

    # 1/3 doğrulama parçasında değerlendir (genel ve her boyut ayrı)
    y_true, y_pred = [], []
    by_label = {}
    for r in val_rows:
        is_bad = 0 if r["label"] == "iyi" else 1
        rejected = (
            combo_blur_score(r, refs) < min_combo_blur
            or exposure_bad_score(r, refs) > max_exp_score
            or r["dark_clipped_ratio"] > 0.05
            or r["bright_clipped_ratio"] > 0.05
            or r["marker_found"] == 0
            or r["area_ratio"] < 0.006
            or r["area_ratio"] > 0.16
            or r["min_margin_ratio"] < 0.025
        )
        y_true.append(is_bad)
        y_pred.append(1 if rejected else 0)
        by_label.setdefault(r["label"], {"total": 0, "rejected": 0})
        by_label[r["label"]]["total"] += 1
        by_label[r["label"]]["rejected"] += int(rejected)

    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    return {
        "thresholds_from_train": {
            "min_combo_blur_norm": min_combo_blur,
            "train_blur_auc": round(b_auc, 4),
            "train_blur_tpr": round(b_tpr, 4),
            "train_blur_fpr": round(b_fpr, 4),
            "max_exposure_bad_score": max_exp_score,
            "train_exp_auc": round(p_auc, 4),
            "max_dark_clipped": 0.05,
            "max_bright_clipped": 0.05,
            "min_area_ratio": 0.006,
            "max_area_ratio": 0.16,
            "min_margin_ratio": 0.025,
        },
        "validation_1_3": {
            "n_val": len(val_rows),
            "confusion_matrix": {"TN_good_accept": tn, "FP_good_reject": fp, "FN_bad_accept": fn, "TP_bad_reject": tp},
            "bad_recall_pct": round(tp / (tp + fn) * 100, 2),
            "good_false_reject_pct": round(fp / (tn + fp) * 100, 2),
            "by_label": by_label,
        },
    }


def main() -> None:
    rows = load_rows()
    borderline = [r for r in rows if r["label"] == "sinirda"]
    clean = [r for r in rows if r["label"] != "sinirda"]

    strat_key = [f"{r['surface']}_{r['label']}" for r in clean]
    train_rows, val_rows = train_test_split(clean, test_size=1 / 3, random_state=42, stratify=strat_key)

    refs = compute_surface_refs(train_rows)
    roc_info = plot_all_charts(clean, refs)
    eval_info = calibrate_and_validate(train_rows, val_rows, refs)

    summary = {
        "counts": {"total": len(rows), "sinirda": len(borderline), "clean": len(clean), "train": len(train_rows), "val": len(val_rows)},
        "surface_refs_from_train": refs,
        "roc": roc_info,
        "calibration_and_validation": eval_info,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Toplam: {len(rows)} | Sinirda: {len(borderline)} | 2/3 Egitim: {len(train_rows)} | 1/3 Dogrulama: {len(val_rows)}\n")
    print("3 BOYUT AUC:", roc_info["dimension_auc"])
    print("TUM BULANIKLIK AUC:", roc_info["all_blur_auc"])
    print("\n1/3 DOGRULAMA SONUCU:")
    print(json.dumps(eval_info["validation_1_3"], indent=2, ensure_ascii=False))
    print(f"\nKaydedildi -> {OUT_JSON}, {OUT_ROC_ALL}, {OUT_ROC_SURF}, {OUT_ROC_DIMS}")


if __name__ == "__main__":
    main()
    