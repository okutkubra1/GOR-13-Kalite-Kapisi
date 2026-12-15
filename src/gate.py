import time
from dataclasses import asdict, dataclass

import numpy as np 

from src.blur import fft_high_freq_ratio, laplacian_variance, tenengrad_score
from src.exposure import exposure_metrics
from src.framing import framing_metrics
from src.preprocess import prepare_image


@dataclass
class GateThresholds:
    """Kalite kapısının kabul/ret eşik değerleri (ROC ile sonradan güncelleneblir). """
    min_laplacian: float = 50.0
    min_tenengrad: float = 1000.0
    min_fft_ratio: float = 0.03
    max_dark_clipped: float = 0.05
    max_bright_clipped: float = 0.05
    min_median_brightness: float = 40.0
    max_median_brightness: float = 220.0
    min_area_ratio: float = 0.01
    max_area_ratio: float = 0.25
    min_margin_ratio: float = 0.03

def evaluate_image(
    image: np.ndarray,
    thresholds: GateThresholds | None = None,
    denoise: bool = False,
) -> dict:
    """Fotoğrafı 3 değerlendiriciden geçirir, karar ve tüm ret sebeplerini döndürür."""
    t0 = time.perf_counter()
    th = thresholds or GateThresholds()

    gray = prepare_image(image, target_width=1024, denoise=denoise)

    # 1. Üç bağımsız değerlendiriciyi çalıştır
    lap = laplacian_variance(gray)
    ten = tenengrad_score(gray)
    fft = fft_high_freq_ratio(gray)
    exp = exposure_metrics(gray)
    frm = framing_metrics(gray)

    # 2. Tüm başarısız ölçütleri topla (ilk hatada durma!)
    reasons: list[dict] = []

    if lap < th.min_laplacian:
        reasons.append({"code": "blur_laplacian", "metric": "laplacian", "value": round(lap, 2), "threshold": th.min_laplacian})
    if ten < th.min_tenengrad:
        reasons.append({"code": "blur_tenengrad", "metric": "tenengrad", "value": round(ten, 2), "threshold": th.min_tenengrad})
    if fft < th.min_fft_ratio:
        reasons.append({"code": "blur_fft", "metric": "fft_ratio", "value": round(fft, 4), "threshold": th.min_fft_ratio})

    if exp["dark_clipped_ratio"] > th.max_dark_clipped:
        reasons.append({"code": "underexposed_clipped", "metric": "dark_clipped_ratio", "value": round(exp["dark_clipped_ratio"], 4), "threshold": th.max_dark_clipped})
    if exp["bright_clipped_ratio"] > th.max_bright_clipped:
        reasons.append({"code": "overexposed_clipped", "metric": "bright_clipped_ratio", "value": round(exp["bright_clipped_ratio"], 4), "threshold": th.max_bright_clipped})
    if exp["median_brightness"] < th.min_median_brightness:
        reasons.append({"code": "too_dark", "metric": "median_brightness", "value": round(exp["median_brightness"], 1), "threshold": th.min_median_brightness})
    if exp["median_brightness"] > th.max_median_brightness:
        reasons.append({"code": "too_bright", "metric": "median_brightness", "value": round(exp["median_brightness"], 1), "threshold": th.max_median_brightness})

    if not frm["marker_found"]:
        reasons.append({"code": "marker_not_found", "metric": "marker_found", "value": False, "threshold": True})
    else:
        if frm["area_ratio"] < th.min_area_ratio:
            reasons.append({"code": "framing_too_far", "metric": "area_ratio", "value": round(frm["area_ratio"], 4), "threshold": th.min_area_ratio})
        if frm["area_ratio"] > th.max_area_ratio:
            reasons.append({"code": "framing_too_close", "metric": "area_ratio", "value": round(frm["area_ratio"], 4), "threshold": th.max_area_ratio})
        if frm["min_margin_ratio"] < th.min_margin_ratio:
            reasons.append({"code": "framing_edge_cutoff", "metric": "min_margin_ratio", "value": round(frm["min_margin_ratio"], 4), "threshold": th.min_margin_ratio})

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "accepted": len(reasons) == 0,
        "reasons": reasons,
        "metrics": {
            "laplacian": round(lap, 2),
            "tenengrad": round(ten, 2),
            "fft_ratio": round(fft, 4),
            "dark_clipped_ratio": round(exp["dark_clipped_ratio"], 4),
            "bright_clipped_ratio": round(exp["bright_clipped_ratio"], 4),
            "median_brightness": round(exp["median_brightness"], 1),
            "marker_found": frm["marker_found"],
            "area_ratio": round(frm["area_ratio"], 4),
            "min_margin_ratio": round(frm["min_margin_ratio"], 4),
        },
        "thresholds": asdict(th),
        "elapsed_ms": elapsed_ms,
    }


