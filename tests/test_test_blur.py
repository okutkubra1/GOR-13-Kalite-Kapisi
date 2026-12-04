import cv2
import numpy as np

#fonksiyon çağırır
from src.blur import fft_high_freq_ratio, laplacian_variance, tenengrad_score 
from src.preprocess import prepare_image


def make_checkerboard(size: int = 512, block: int = 32) -> np.ndarray: #bilgisayarda 512x512 boyutunda 16x16 piksellik siyah beyaz satranç tahtası üretir
    """test için keskin siyah-beyaz satranç tahtası görüntüsü üretir. """
    grid = (np.indices((size, size)) // block).sum(axis=0) % 2
    return (grid * 255).astype(np.uint8)


def test_blur_metrics_decrase_with_guassian_blur(): #adı test_ ile başlayan her fonksiyonu bulup otomatik çalıştırır
    """ bulanıklık arttıkça 3 ölçütün de tekdüze düştüğünü doğrular. """
    sharp = make_checkerboard() #keskin görüntüyü üretir
    #sırasıyla gauss bulanıklığı uygulanır
    blur_light = cv2.GaussianBlur(sharp, (5, 5), 0)
    blur_medium = cv2.GaussianBlur(sharp,(11, 11), 0)
    blur_heavy = cv2.GaussianBlur(sharp, (21, 21), 0)

    images = [sharp, blur_light, blur_medium, blur_heavy]
    
    #bulanıklıkları tek tek dener. test tutmazsa kırmızı hata verir
    for metric in (laplacian_variance, tenengrad_score, fft_high_freq_ratio):
        scores = [metric(img) for img in images] 
        assert scores [0] > scores [1] > scores [2] > scores[3]


def test_prepare_image_resize_and_converts_to_gray():
    """Renkli ve büyük görüntünün 1024 px genişlikte griye çevrildiğini doğrular."""
    color_img = np.zeros((1024, 2048, 3), dtype=np.uint8) #boş bir sahte renkli fotoğraf üretir
    result = prepare_image(color_img, target_width=1024) 
    assert result.ndim == 2 #çıktının gerçekten 2 boyutlu(gri) olduğunu doğrular
    assert result.shape == (512, 1024) #genişlik yarıya indiğinde yüksekliğin de aynı oranda yarıya düştüğünü doğrular.   
