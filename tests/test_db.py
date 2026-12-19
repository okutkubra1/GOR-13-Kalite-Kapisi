import numpy as np

from src.db import get_rejection_stats, save_evaluation
from src.gate import evaluate_image


def test_save_evaluation_and_rejection_stats(tmp_path):
    """Kayıt ekleme ve ret sebeplerine göre sayım sorgusunu geçici DB'de doğrular."""
    test_db = tmp_path / "test_gate.db"

    dark_img = np.full((600, 800, 3), 2, dtype=np.uint8)
    result = evaluate_image(dark_img)
    result["filename"] = "karanlik_test.jpg"

    eval_id = save_evaluation(result, db_path=test_db)
    assert eval_id == 1

    stats = get_rejection_stats(db_path=test_db)
    assert stats["total_evaluations"] == 1
    assert stats["accepted_count"] == 0
    assert stats["rejected_count"] == 1
    assert stats["rejection_reason_counts"]["too_dark"] == 1
    assert stats["rejection_reason_counts"]["marker_not_found"] == 1