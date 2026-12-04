#BULANIKLIK ÖLÇÜTÜ

import cv2
import numpy as np


def laplacian_variance(gray_image: np.ndarray) -> float:
    """Gri görüntüde Laplacian varyansını (CV_64F) hesaplar.
    Yüksek değer = daha net."""
    laplacian = cv2.Laplacian(gray_image, cv2.CV_64F) #Gri görünütye 64 bit hassasiyetle laplacian süzgeci uygular
    return float(laplacian.var()) #Çıkan matrisin varyansını hesaplar ve floata çevirip döndürür.


def tenengrad_score(gray_image: np.ndarray, ksize: int = 3) -> float:
    """Sobel gradyan enerjisi (tenengrad) ortalamsını hesaplar. Yüksek değer = daha net."""
    gx = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=ksize) #yatay yöndeki parlaklık değişimi
    gy = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=ksize) #dikey yöndeki parlaklık değişimi
    gradient_energy = gx**2 + gy**2         #her pikselin toplam kenar enerjisi 
    return float(np.mean(gradient_energy)) #ortalmaa kenar enerjisini döndürdük


def fft_high_freq_ratio(gray_image: np.ndarray, radius_ratio: float = 0.1) -> float:
    """FFT güç spektrumunda yüksek frekans enerjisinin toplam enerjiye oranını hesaplar."""
    centered = gray_image.astype (np.float64) - np.mean(gray_image) #Ortalama parlaklığı (DC bileşenini) çıkarır ki sadece ortam ışığı değişince netlik oranı bozulmasın.
    fshift = np.fft.fftshift(np.fft.fft2(centered)) #2 boyutlu Fourier dönüşümü alır ve düşük frekansları görüntünün tam ortasına taşır
    energy = np.abs(fshift) ** 2 #Her frekansın enerjisini hesaplar.

    total_energy = float(np.sum(energy)) 
    if total_energy == 0.0: #sıfıra bölme hatasını engeller 
        return 0.0

    h, w = gray_image.shape[:2]
    cy, cx = h // 2, w // 2
    radius = min(h, w) * radius_ratio
    y, x = np.ogrid[:h, :w]
    high_freq_mask = (y - cy) ** 2 + (x - cx) ** 2 > radius**2 

    high_freq_energy = float(np.sum(energy[high_freq_mask]))
    return high_freq_energy / total_energy  #Yüksek frekans payını (0 ile 1 arasında) döndürür.


