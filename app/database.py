"""
Lapisan penyimpanan SQLite untuk riwayat hasil identifikasi kondisi gigi.
Tidak berisi data dummy — hanya menyimpan hasil inferensi nyata dari model MobileNetV2.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class HistoryDatabase:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS identification_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_filename TEXT NOT NULL,
                    saved_image_path TEXT NOT NULL,
                    gradcam_image_path TEXT,
                    tooth_type TEXT NOT NULL DEFAULT 'Umum / Tidak Ditentukan',
                    predicted_label TEXT NOT NULL,
                    is_caries INTEGER NOT NULL,
                    confidence_score REAL NOT NULL,
                    prob_healthy REAL NOT NULL,
                    prob_caries REAL NOT NULL,
                    quality_json TEXT,
                    model_version TEXT,
                    notes TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_record(
        self,
        original_filename: str,
        saved_image_path: str,
        gradcam_image_path: Optional[str],
        tooth_type: str,
        predicted_label: str,
        is_caries: bool,
        confidence_score: float,
        prob_healthy: float,
        prob_caries: float,
        quality_metrics: Dict[str, Any],
        model_version: str,
        notes: str = "",
    ) -> int:
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO identification_history (
                    original_filename,
                    saved_image_path,
                    gradcam_image_path,
                    tooth_type,
                    predicted_label,
                    is_caries,
                    confidence_score,
                    prob_healthy,
                    prob_caries,
                    quality_json,
                    model_version,
                    notes,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    original_filename,
                    saved_image_path,
                    gradcam_image_path,
                    tooth_type,
                    predicted_label,
                    1 if is_caries else 0,
                    float(confidence_score),
                    float(prob_healthy),
                    float(prob_caries),
                    json.dumps(quality_metrics, ensure_ascii=False),
                    model_version,
                    notes,
                    created_at,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def _deserialize_row(self, row: sqlite3.Row) -> Dict[str, Any]:
        item = dict(row)
        item["is_caries"] = bool(item["is_caries"])
        try:
            item["quality"] = json.loads(item["quality_json"]) if item.get("quality_json") else {}
        except json.JSONDecodeError:
            item["quality"] = {}
        return item

    def get_by_id(self, record_id: int) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM identification_history WHERE id = ?",
                (record_id,),
            ).fetchone()
            return self._deserialize_row(row) if row else None

    def list_records(
        self,
        category_filter: Optional[str] = None,
        search_query: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM identification_history WHERE 1=1"
        params: List[Any] = []

        if category_filter == "sehat":
            query += " AND is_caries = 0"
        elif category_filter == "karies":
            query += " AND is_caries = 1"

        if search_query:
            like = f"%{search_query.strip()}%"
            query += " AND (original_filename LIKE ? OR tooth_type LIKE ? OR predicted_label LIKE ? OR notes LIKE ?)"
            params.extend([like, like, like, like])

        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._deserialize_row(r) for r in rows]

    def delete_record(self, record_id: int) -> Optional[Dict[str, Any]]:
        existing = self.get_by_id(record_id)
        if not existing:
            return None
        with self._get_connection() as conn:
            conn.execute("DELETE FROM identification_history WHERE id = ?", (record_id,))
            conn.commit()
        return existing

    def clear_all(self) -> List[Dict[str, Any]]:
        records = self.list_records(limit=10000)
        with self._get_connection() as conn:
            conn.execute("DELETE FROM identification_history")
            conn.commit()
        return records

    def get_statistics(self) -> Dict[str, Any]:
        with self._get_connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN is_caries = 0 THEN 1 ELSE 0 END) AS total_healthy,
                    SUM(CASE WHEN is_caries = 1 THEN 1 ELSE 0 END) AS total_caries,
                    AVG(confidence_score) AS avg_confidence
                FROM identification_history
                """
            ).fetchone()

            total = int(row["total"] or 0)
            total_healthy = int(row["total_healthy"] or 0)
            total_caries = int(row["total_caries"] or 0)
            avg_confidence = round(float(row["avg_confidence"] or 0.0), 2)

            return {
                "total": total,
                "total_healthy": total_healthy,
                "total_caries": total_caries,
                "avg_confidence": avg_confidence,
            }
