"""
SQLite 藥化記憶庫 + JSON 匯出/匯入 + Few-Shot 學習檢索模組

功能：
- 將使用者校正過的藥物拆解結果（含手動增刪後的子結構圖、字母關聯、口訣、藥化筆記）持久化至 SQLite。
- 下次查詢相同藥物時優先載入已校正版本，避免 AI 重複犯錯。
- 支援一鍵匯出/匯入 JSON，方便備份、分享或期末專題展示。
- 根據藥名字尾（如 -prazole, -statin, -sartan, -floxacin）與共同子結構，
  自動挑選最相關的使用者校正紀錄作為 Few-Shot 範例注入 Gemini Prompt。
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "memory.db"

# 常見藥學 INN 字幹/字尾，用於 Few-shot 相關性配對
PHARMACY_STEMS = (
    "prazole",
    "statin",
    "sartan",
    "dipine",
    "floxacin",
    "cillin",
    "cycline",
    "mycin",
    "conazole",
    "barbital",
    "tidine",
    "setron",
    "triptan",
    "gliptin",
    "gliflozin",
    "glitazone",
    "zosin",
    "coxib",
    "zepam",
    "zolam",
    "olol",
    "pril",
    "caine",
    "vir",
    "nib",
    "mab",
    "parin",
    "xaban",
    "gatran",
)


def normalize_drug_key(name: str) -> str:
    return " ".join((name or "").strip().lower().split())


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class MemoryDB:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS drug_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    drug_key TEXT UNIQUE NOT NULL,
                    drug_name TEXT NOT NULL,
                    cid INTEGER,
                    iupac_name TEXT DEFAULT '',
                    molecular_formula TEXT DEFAULT '',
                    molecular_weight TEXT DEFAULT '',
                    smiles TEXT DEFAULT '',
                    pubchem_url TEXT DEFAULT '',
                    main_image_path TEXT DEFAULT '',
                    substructures_json TEXT DEFAULT '[]',
                    drug_class TEXT DEFAULT '',
                    class_common_structure_text TEXT DEFAULT '',
                    class_common_structure_query TEXT DEFAULT '',
                    class_common_structure_cid INTEGER,
                    class_common_structure_url TEXT DEFAULT '',
                    class_common_structure_image_path TEXT DEFAULT '',
                    class_common_structure_source TEXT DEFAULT 'none',
                    letter_analysis TEXT DEFAULT '',
                    mnemonic TEXT DEFAULT '',
                    sar_notes TEXT DEFAULT '',
                    note_images_json TEXT DEFAULT '[]',
                    is_user_corrected INTEGER DEFAULT 0,
                    correction_notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            # 自動遷移：若既有 memory.db 缺少新欄位，自動補上不影響原有資料
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(drug_memory)").fetchall()
            }
            migrations = {
                "drug_class": "TEXT DEFAULT ''",
                "class_common_structure_text": "TEXT DEFAULT ''",
                "class_common_structure_query": "TEXT DEFAULT ''",
                "class_common_structure_cid": "INTEGER",
                "class_common_structure_url": "TEXT DEFAULT ''",
                "class_common_structure_image_path": "TEXT DEFAULT ''",
                "class_common_structure_source": "TEXT DEFAULT 'none'",
                "note_images_json": "TEXT DEFAULT '[]'",
            }
            for col_name, col_def in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE drug_memory ADD COLUMN {col_name} {col_def}")

            conn.execute("CREATE INDEX IF NOT EXISTS idx_drug_cid ON drug_memory(cid)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_drug_corrected ON drug_memory(is_user_corrected)")

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        try:
            d["substructures"] = json.loads(d.get("substructures_json") or "[]")
        except json.JSONDecodeError:
            d["substructures"] = []
        try:
            d["note_images"] = json.loads(d.get("note_images_json") or "[]")
        except json.JSONDecodeError:
            d["note_images"] = []
        d["is_user_corrected"] = bool(d.get("is_user_corrected", 0))
        return d

    def get_drug(self, query: str) -> Optional[Dict[str, Any]]:
        """依藥物名稱或 CID 查詢記憶庫。"""
        q = (query or "").strip()
        if not q:
            return None
        key = normalize_drug_key(q)

        with self._connect() as conn:
            if q.isdigit():
                row = conn.execute(
                    "SELECT * FROM drug_memory WHERE cid = ? ORDER BY is_user_corrected DESC, updated_at DESC LIMIT 1",
                    (int(q),),
                ).fetchone()
                if row:
                    return self._row_to_dict(row)

            row = conn.execute(
                "SELECT * FROM drug_memory WHERE drug_key = ? OR LOWER(drug_name) = ? LIMIT 1",
                (key, key),
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def get_drug_by_cid(self, cid: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM drug_memory WHERE cid = ? ORDER BY is_user_corrected DESC, updated_at DESC LIMIT 1",
                (int(cid),),
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def save_drug(self, record: Dict[str, Any], is_user_corrected: bool = True) -> Dict[str, Any]:
        """新增或更新藥物記憶庫紀錄。"""
        drug_name = str(record.get("drug_name") or "").strip()
        if not drug_name:
            raise ValueError("無法儲存：缺少藥物名稱。")

        drug_key = normalize_drug_key(record.get("drug_key") or drug_name)
        now = _now_str()
        substructures = record.get("substructures") or []
        substructures_json = json.dumps(substructures, ensure_ascii=False)
        note_images = record.get("note_images") or []
        note_images_json = json.dumps(note_images, ensure_ascii=False)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, created_at FROM drug_memory WHERE drug_key = ?",
                (drug_key,),
            ).fetchone()

            if existing:
                conn.execute(
                    """
                    UPDATE drug_memory
                    SET drug_name = ?,
                        cid = ?,
                        iupac_name = ?,
                        molecular_formula = ?,
                        molecular_weight = ?,
                        smiles = ?,
                        pubchem_url = ?,
                        main_image_path = ?,
                        substructures_json = ?,
                        drug_class = ?,
                        class_common_structure_text = ?,
                        class_common_structure_query = ?,
                        class_common_structure_cid = ?,
                        class_common_structure_url = ?,
                        class_common_structure_image_path = ?,
                        class_common_structure_source = ?,
                        letter_analysis = ?,
                        mnemonic = ?,
                        sar_notes = ?,
                        note_images_json = ?,
                        is_user_corrected = ?,
                        correction_notes = ?,
                        updated_at = ?
                    WHERE drug_key = ?
                    """,
                    (
                        drug_name,
                        record.get("cid"),
                        str(record.get("iupac_name") or ""),
                        str(record.get("molecular_formula") or ""),
                        str(record.get("molecular_weight") or ""),
                        str(record.get("smiles") or ""),
                        str(record.get("pubchem_url") or ""),
                        str(record.get("main_image_path") or ""),
                        substructures_json,
                        str(record.get("drug_class") or ""),
                        str(record.get("class_common_structure_text") or ""),
                        str(record.get("class_common_structure_query") or ""),
                        record.get("class_common_structure_cid"),
                        str(record.get("class_common_structure_url") or ""),
                        str(record.get("class_common_structure_image_path") or ""),
                        str(record.get("class_common_structure_source") or "none"),
                        str(record.get("letter_analysis") or ""),
                        str(record.get("mnemonic") or ""),
                        str(record.get("sar_notes") or ""),
                        note_images_json,
                        1 if is_user_corrected else 0,
                        str(record.get("correction_notes") or ""),
                        now,
                        drug_key,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO drug_memory (
                        drug_key, drug_name, cid, iupac_name, molecular_formula,
                        molecular_weight, smiles, pubchem_url, main_image_path,
                        substructures_json, drug_class, class_common_structure_text,
                        class_common_structure_query, class_common_structure_cid,
                        class_common_structure_url, class_common_structure_image_path,
                        class_common_structure_source, letter_analysis, mnemonic, sar_notes,
                        note_images_json, is_user_corrected, correction_notes, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        drug_key,
                        drug_name,
                        record.get("cid"),
                        str(record.get("iupac_name") or ""),
                        str(record.get("molecular_formula") or ""),
                        str(record.get("molecular_weight") or ""),
                        str(record.get("smiles") or ""),
                        str(record.get("pubchem_url") or ""),
                        str(record.get("main_image_path") or ""),
                        substructures_json,
                        str(record.get("drug_class") or ""),
                        str(record.get("class_common_structure_text") or ""),
                        str(record.get("class_common_structure_query") or ""),
                        record.get("class_common_structure_cid"),
                        str(record.get("class_common_structure_url") or ""),
                        str(record.get("class_common_structure_image_path") or ""),
                        str(record.get("class_common_structure_source") or "none"),
                        str(record.get("letter_analysis") or ""),
                        str(record.get("mnemonic") or ""),
                        str(record.get("sar_notes") or ""),
                        note_images_json,
                        1 if is_user_corrected else 0,
                        str(record.get("correction_notes") or ""),
                        now,
                        now,
                    ),
                )

        saved = self.get_drug(drug_key)
        assert saved is not None
        return saved

    def delete_drug(self, drug_key_or_name: str) -> bool:
        key = normalize_drug_key(drug_key_or_name)
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM drug_memory WHERE drug_key = ? OR LOWER(drug_name) = ?",
                (key, key),
            )
            return cur.rowcount > 0

    def list_drugs(self, search_text: str = "", only_corrected: bool = False) -> List[Dict[str, Any]]:
        """列出記憶庫中的所有藥物，支援關鍵字搜尋與僅看手動校正項目。"""
        query = "SELECT * FROM drug_memory WHERE 1=1"
        params: List[Any] = []

        if only_corrected:
            query += " AND is_user_corrected = 1"

        if search_text and search_text.strip():
            like = f"%{search_text.strip()}%"
            query += (
                " AND (drug_name LIKE ? OR drug_class LIKE ? OR class_common_structure_text LIKE ? "
                "OR iupac_name LIKE ? OR mnemonic LIKE ? OR substructures_json LIKE ? OR sar_notes LIKE ?)"
            )
            params.extend([like, like, like, like, like, like, like])

        query += " ORDER BY is_user_corrected DESC, updated_at DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_stats(self) -> Dict[str, int]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM drug_memory").fetchone()[0]
            corrected = conn.execute("SELECT COUNT(*) FROM drug_memory WHERE is_user_corrected = 1").fetchone()[0]
            return {"total": int(total), "corrected": int(corrected)}

    def get_few_shot_examples(
        self,
        target_drug_name: str,
        target_substructure_names: List[str],
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        從「使用者已手動校正」的紀錄中，挑選最相關的 Few-Shot 範例給 LLM 學習：
        1. 同藥學字尾/字幹（如 -prazole, -statin, -sartan）加權最高
        2. 共同子結構（如皆含 pyridine、benzimidazole）次之
        3. 附有校正備註（correction_notes）者優先
        """
        target_low = normalize_drug_key(target_drug_name)
        target_stems = {s for s in PHARMACY_STEMS if s in target_low}
        target_subs = {s.strip().lower() for s in target_substructure_names if s}

        corrected_rows = self.list_drugs(only_corrected=True)
        scored: List[Tuple[int, str, Dict[str, Any]]] = []

        for rec in corrected_rows:
            rec_key = normalize_drug_key(rec.get("drug_name", ""))
            if rec_key == target_low:
                continue  # 不拿自己當範例

            score = 0
            # 同類藥字尾加分
            for stem in target_stems:
                if stem in rec_key:
                    score += 6

            # 共同子結構加分
            rec_subs = {str(s.get("name", "")).strip().lower() for s in rec.get("substructures", [])}
            overlap = target_subs.intersection(rec_subs)
            score += len(overlap) * 2

            # 有寫校正提醒者加分
            if (rec.get("correction_notes") or "").strip():
                score += 2

            scored.append((score, str(rec.get("updated_at") or ""), rec))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def export_to_json(self, output_path: Path) -> Path:
        """匯出整個 SQLite 記憶庫為可讀性高的 UTF-8 JSON 檔。"""
        records = self.list_drugs()
        clean_records = []
        for r in records:
            clean_records.append(
                {
                    "drug_key": r["drug_key"],
                    "drug_name": r["drug_name"],
                    "cid": r["cid"],
                    "iupac_name": r["iupac_name"],
                    "molecular_formula": r["molecular_formula"],
                    "molecular_weight": r["molecular_weight"],
                    "smiles": r["smiles"],
                    "pubchem_url": r["pubchem_url"],
                    "main_image_path": r["main_image_path"],
                    "substructures": r["substructures"],
                    "drug_class": r.get("drug_class", ""),
                    "class_common_structure_text": r.get("class_common_structure_text", ""),
                    "class_common_structure_query": r.get("class_common_structure_query", ""),
                    "class_common_structure_cid": r.get("class_common_structure_cid"),
                    "class_common_structure_url": r.get("class_common_structure_url", ""),
                    "class_common_structure_image_path": r.get("class_common_structure_image_path", ""),
                    "class_common_structure_source": r.get("class_common_structure_source", "none"),
                    "letter_analysis": r["letter_analysis"],
                    "mnemonic": r["mnemonic"],
                    "sar_notes": r["sar_notes"],
                    "note_images": r.get("note_images", []),
                    "is_user_corrected": r["is_user_corrected"],
                    "correction_notes": r["correction_notes"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
            )

        payload = {
            "app": "MedChem Structure & Mnemonic Memory Bank",
            "version": 1,
            "exported_at": _now_str(),
            "count": len(clean_records),
            "records": clean_records,
        }
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return output_path

    def import_from_json(self, json_path: Path) -> Tuple[int, int]:
        """從 JSON 檔匯入並合併至 SQLite 記憶庫，回傳 (成功筆數, 跳過筆數)。"""
        raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("records"), list):
            items = raw["records"]
        elif isinstance(raw, list):
            items = raw
        else:
            raise ValueError("JSON 格式不正確，需包含 'records' 陣列或直接為陣列。")

        imported = 0
        skipped = 0
        for item in items:
            if not isinstance(item, dict) or not item.get("drug_name"):
                skipped += 1
                continue
            self.save_drug(item, is_user_corrected=bool(item.get("is_user_corrected", True)))
            imported += 1
        return imported, skipped
