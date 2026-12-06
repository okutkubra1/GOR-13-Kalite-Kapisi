import numpy as np


def exposure_metrics(gray_image: np.ndarray) -> dict[str, float]:
    """Pozlama ölçütlerini hesaplar: karanlık (<5), parlak (>250) oranları ve medyan parlaklık."""
    total_pixels = gray_image.size #görüntüdeki toplam piksel  sayısını alır (genişlik x yükseklik)
    dark_clipped_ratio = float(np.sum(gray_image < 5) / total_pixels) 
    bright_clipped_ratio = float(np.sum(gray_image > 250) / total_pixels)
    median_brightness = float(np.median(gray_image)) #tüm piksellerin ortanca parlaklık değerini bulur (0-255)

    return {
        "dark_clipped_ratio": dark_clipped_ratio,
        "bright_clipped_ratio": bright_clipped_ratio,
        "median_brightness": median_brightness,
    } #üç sonucu etiketleriyle birlikte bir sözcük olarak geri döndürür
