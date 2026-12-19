import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB_PATH = Path("data/quality_gate.db")


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """SQLite veritabanına bağlantı açar (klasör yoksa oluşturur)."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Kararlar ve ret sebepleri tablolarını oluşturur."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT,
                accepted INTEGER NOT NULL,
                elapsed_ms REAL NOT NULL,
                laplacian REAL NOT NULL,
                tenengrad REAL NOT NULL,
                fft_ratio REAL NOT NULL,
                median_brightness REAL NOT NULL,
                dark_clipped_ratio REAL NOT NULL,
                bright_clipped_ratio REAL NOT NULL,
                marker_found INTEGER NOT NULL,
                area_ratio REAL NOT NULL,
                min_margin_ratio REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rejection_reasons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                evaluation_id INTEGER NOT NULL,
                code TEXT NOT NULL,
                metric TEXT NOT NULL,
                value TEXT NOT NULL,
                threshold TEXT NOT NULL,
                FOREIGN KEY (evaluation_id) REFERENCES evaluations(id)
            )
            """
        )


def save_evaluation(result: dict, db_path: Path | str = DEFAULT_DB_PATH) -> int:
    """Kalite kapısı sonucunu ve ret sebeplerini SQLite'a kaydeder."""
    init_db(db_path)
    m = result["metrics"]
    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO evaluations (
                created_at, filename, accepted, elapsed_ms,
                laplacian, tenengrad, fft_ratio,
                median_brightness, dark_clipped_ratio, bright_clipped_ratio,
                marker_found, area_ratio, min_margin_ratio
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                result.get("filename"),
                int(result["accepted"]),
                float(result["elapsed_ms"]),
                float(m["laplacian"]),
                float(m["tenengrad"]),
                float(m["fft_ratio"]),
                float(m["median_brightness"]),
                float(m["dark_clipped_ratio"]),
                float(m["bright_clipped_ratio"]),
                int(m["marker_found"]),
                float(m["area_ratio"]),
                float(m["min_margin_ratio"]),
            ),
        )
        eval_id = int(cur.lastrowid)

        for r in result.get("reasons", []):
            conn.execute(
                """
                INSERT INTO rejection_reasons (evaluation_id, code, metric, value, threshold)
                VALUES (?, ?, ?, ?, ?)
                """,
                (eval_id, r["code"], r["metric"], str(r["value"]), str(r["threshold"])),
            )

    return eval_id


def get_rejection_stats(db_path: Path | str = DEFAULT_DB_PATH) -> dict:
    """Toplam karar özetini ve ret sebeplerine göre sayımı döndürür."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        summary = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(accepted), 0) AS accepted_count
            FROM evaluations
            """
        ).fetchone()

        rows = conn.execute(
            """
            SELECT code, COUNT(*) AS count
            FROM rejection_reasons
            GROUP BY code
            ORDER BY count DESC
            """
        ).fetchall()

    total = int(summary["total"])
    accepted_count = int(summary["accepted_count"])
    return {
        "total_evaluations": total,
        "accepted_count": accepted_count,
        "rejected_count": total - accepted_count,
        "rejection_reason_counts": {row["code"]: int(row["count"]) for row in rows},
    }