import numpy as np

from src.exposure import exposure_metrics


def test_dark_image_clips_dark_side():
    """Çok karanlık görüntüde karanlık kırpılma oranının 1.0 olduğunu doğrular"""
    dark_img = np.full((256, 256), 2, dtype = np.uint8)
    result = exposure_metrics(dark_img)
    assert result["dark_clipped_ratio"] == 1.0
    assert result["bright_clipped_ratio"] == 0.0
    assert result["median_brightness"] == 2.0


def test_bright_image_clips_bright_side():
    """Aşırı parlak görüntüde parlak kırpıma oranının 1.0 olduğunu doğrular."""
    bright_img = np.full((256, 256), 253, dtype=np.uint8)
    result = exposure_metrics(bright_img)
    assert result["bright_clipped_ratio"] == 1.0
    assert result["dark_clipped_ratio"] == 0.0
    assert result["median_brightness"] == 253.0

def test_balanced_image_has_no_clipping():
    """Dengeli orta gri görüntüde kırpılma olmadığını doğrular."""
    mid_img = np.full((256,256), 128, dtype=np.uint8)
    result = exposure_metrics(mid_img)
    assert result["dark_clipped_ratio"] == 0.0
    assert result["bright_clipped_ratio"] == 0.0
    assert result["median_brightness"] == 128.0
