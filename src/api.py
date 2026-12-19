import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from src.db import get_rejection_stats, init_db, save_evaluation
from src.gate import evaluate_image

app = FastAPI(
    title="GOR-13 Yüzey Denetim Kalite Kapısı",
    description="Fotoğrafları bulanıklık, pozlama ve kadraj ölçütlerine göre değerlendirir.",
    version="0.2.0",
)

init_db()


@app.get("/health")
def health() -> dict[str, str]:
    """Servisin ayakta olduğunu kontrol eder."""
    return {"status": "ok"}


@app.post("/evaluate")
async def evaluate_photo(file: UploadFile = File(...), denoise: bool = False) -> dict:
    """Yüklenen fotoğrafı kalite kapısından geçirir, SQLite'a kaydeder ve sonucu döndürür."""
    raw_bytes = await file.read()
    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Geçerli bir görüntü dosyası gönderin.")

    result = evaluate_image(image, denoise=denoise)
    result["filename"] = file.filename
    result["evaluation_id"] = save_evaluation(result)
    return result


@app.get("/stats")
def stats() -> dict:
    """Toplam değerlendirme özetini ve en sık görülen ret sebeplerini döndürür."""
    return get_rejection_stats()