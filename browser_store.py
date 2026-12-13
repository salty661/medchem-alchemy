"""
每台電腦獨立的瀏覽器記憶庫模組 (Per-Browser Local Storage Store)

設計重點：
1. 每個使用者的筆記存在「自己電腦的瀏覽器 (gr.BrowserState / localStorage)」中，
   不同電腦、不同人 100% 獨立隔離，彼此不會互相覆蓋或看到對方的筆記。
2. 為了不超過瀏覽器約 5 MB 的容量限制：
   - PubChem 官方結構圖只存 CID（不存圖片本體），開啟筆記時由伺服器依 CID 即時從快取或 PubChem 補抓。
   - 使用者自行上傳的講義／手繪圖會用 Pillow 自動縮放並壓縮為輕量 JPEG（約 15~40 KB），
     直接封裝在該使用者的瀏覽器筆記裡，就算雲端主機重啟也不會遺失圖片！
3. 完整支援個人化的 Few-Shot 範例檢索，以及 JSON 筆記檔匯出／匯入（方便換電腦搬家或分享給同學）。
"""

from __future__ import annotations

import base64
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from memory_db import PHARMACY_STEMS, normalize_drug_key

# 瀏覽器 localStorage 安全提醒上限（單位 KB，實際瀏覽器上限約 5000 KB）
BROWSER_QUOTA_KB = 4200


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_store(store: Any) -> Dict[str, Dict[str, Any]]:
    """確保 BrowserState 讀回的資料一定是合法字典。"""
    if isinstance(store, dict):
        return dict(store)
    return {}


def compress_image_to_data_uri(
    image_path: str,
    max_side: int = 440,
    quality: int = 78,
) -> Tuple[str, float]:
    """
    將使用者上傳的圖片縮放並壓縮成輕量 JPEG data URI，回傳 (data_uri, 檔案大小 KB)。
    透明背景（PNG/RGBA）會先鋪上純白底色，避免變黑。
    """
    with Image.open(image_path) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = img.convert("RGB")

        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        raw = buf.getvalue()

    b64 = base64.b64encode(raw).decode("ascii")
    data_uri = f"data:image/jpeg;base64,{b64}"
    size_kb = round(len(data_uri) / 1024.0, 1)
    return data_uri, size_kb


def _sanitize_record_for_browser(record: Dict[str, Any], is_user_corrected: bool) -> Dict[str, Any]:
    """
    將紀錄瘦身為適合存入瀏覽器 localStorage 的輕量 JSON 物件：
    - 移除只對本機有效的絕對檔案路徑（PubChem 圖片改由 CID 動態補回）
    - 保留壓縮後的使用者上傳圖片 data URI（class_common_structure_image_data）
    """
    drug_name = str(record.get("drug_name") or "").strip()
    drug_key = normalize_drug_key(record.get("drug_key") or drug_name)
    now = _now_str()

    clean_subs: List[Dict[str, Any]] = []
    for s in record.get("substructures") or []:
        if not isinstance(s, dict):
            continue
        custom_uri = str(s.get("custom_image_data") or "").strip()
        if not custom_uri.startswith("data:image/"):
            custom_uri = ""
        clean_subs.append(
            {
                "name": str(s.get("name") or ""),
                "zh_name": str(s.get("zh_name") or ""),
                "category": str(s.get("category") or ""),
                "cid": s.get("cid"),
                "matched_fragment": str(s.get("matched_fragment") or ""),
                "source": str(s.get("source") or ""),
                "verified": bool(s.get("verified", True)),
                "pubchem_url": str(s.get("pubchem_url") or ""),
                "custom_image_data": custom_uri,
                "note": str(s.get("note") or ""),
                "letter_link": str(s.get("letter_link") or ""),
            }
        )

    cls_source = str(record.get("class_common_structure_source") or "none")
    cls_img_data = str(record.get("class_common_structure_image_data") or "")
    # 若非使用者自訂圖，就不存自訂圖 data URI，省下空間
    if cls_source != "user_upload":
        cls_img_data = ""

    clean_note_images: List[Dict[str, str]] = []
    for img_item in record.get("note_images") or []:
        if not isinstance(img_item, dict):
            continue
        uri = str(img_item.get("data_uri") or "").strip()
        if not uri.startswith("data:image/"):
            continue
        clean_note_images.append(
            {
                "caption": str(img_item.get("caption") or "").strip(),
                "data_uri": uri,
            }
        )

    return {
        "drug_key": drug_key,
        "drug_name": drug_name,
        "cid": record.get("cid"),
        "iupac_name": str(record.get("iupac_name") or ""),
        "molecular_formula": str(record.get("molecular_formula") or ""),
        "molecular_weight": str(record.get("molecular_weight") or ""),
        "smiles": str(record.get("smiles") or ""),
        "pubchem_url": str(record.get("pubchem_url") or ""),
        "substructures": clean_subs,
        "drug_class": str(record.get("drug_class") or ""),
        "class_common_structure_text": str(record.get("class_common_structure_text") or ""),
        "class_common_structure_query": str(record.get("class_common_structure_query") or ""),
        "class_common_structure_cid": record.get("class_common_structure_cid"),
        "class_common_structure_url": str(record.get("class_common_structure_url") or ""),
        "class_common_structure_image_data": cls_img_data,
        "class_common_structure_source": cls_source,
        "letter_analysis": str(record.get("letter_analysis") or ""),
        "mnemonic": str(record.get("mnemonic") or ""),
        "sar_notes": str(record.get("sar_notes") or ""),
        "note_images": clean_note_images,
        "is_user_corrected": bool(is_user_corrected),
        "correction_notes": str(record.get("correction_notes") or ""),
        "created_at": str(record.get("created_at") or now),
        "updated_at": now,
    }


def get_drug(store: Any, query: str) -> Optional[Dict[str, Any]]:
    data = ensure_store(store)
    q = (query or "").strip()
    if not q:
        return None
    key = normalize_drug_key(q)

    if key in data:
        return dict(data[key])

    if q.isdigit():
        target_cid = int(q)
        for rec in data.values():
            if rec.get("cid") == target_cid:
                return dict(rec)

    for rec in data.values():
        if normalize_drug_key(str(rec.get("drug_name") or "")) == key:
            return dict(rec)
    return None


def get_drug_by_cid(store: Any, cid: int) -> Optional[Dict[str, Any]]:
    data = ensure_store(store)
    for rec in data.values():
        if rec.get("cid") == int(cid):
            return dict(rec)
    return None


def save_drug(
    store: Any,
    record: Dict[str, Any],
    is_user_corrected: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """將一筆藥物筆記寫入該使用者的瀏覽器記憶庫，回傳 (新的 store, 已儲存的 record)。"""
    drug_name = str(record.get("drug_name") or "").strip()
    if not drug_name:
        raise ValueError("無法儲存：缺少藥物名稱。")

    data = ensure_store(store)
    key = normalize_drug_key(record.get("drug_key") or drug_name)
    existing = data.get(key)
    if existing and not record.get("created_at"):
        record = dict(record)
        record["created_at"] = existing.get("created_at")

    clean = _sanitize_record_for_browser(record, is_user_corrected=is_user_corrected)
    data[key] = clean

    # 檢查瀏覽器容量是否超過安全上限
    est_kb = estimate_store_size_kb(data)
    if est_kb > BROWSER_QUOTA_KB:
        raise ValueError(
            f"瀏覽器本地筆記空間已達上限（約 {est_kb:.0f} KB / {BROWSER_QUOTA_KB} KB）。"
            f"建議先到「我的藥物筆記本」匯出備份，並刪除不需要的舊紀錄或移除部分自訂圖片。"
        )
    return data, dict(clean)


def delete_drug(store: Any, drug_key_or_name: str) -> Tuple[Dict[str, Dict[str, Any]], bool]:
    data = ensure_store(store)
    key = normalize_drug_key(drug_key_or_name)
    if key in data:
        del data[key]
        return data, True
    for k, rec in list(data.items()):
        if normalize_drug_key(str(rec.get("drug_name") or "")) == key:
            del data[k]
            return data, True
    return data, False


def list_drugs(
    store: Any,
    search_text: str = "",
    only_corrected: bool = False,
) -> List[Dict[str, Any]]:
    data = ensure_store(store)
    kw = (search_text or "").strip().lower()
    items: List[Dict[str, Any]] = []

    for rec in data.values():
        if not isinstance(rec, dict):
            continue
        if only_corrected and not rec.get("is_user_corrected"):
            continue
        if kw:
            subs_blob = " ".join(
                f"{s.get('name', '')} {s.get('zh_name', '')}"
                for s in (rec.get("substructures") or [])
                if isinstance(s, dict)
            )
            blob = " ".join(
                [
                    str(rec.get("drug_name") or ""),
                    str(rec.get("drug_class") or ""),
                    str(rec.get("class_common_structure_text") or ""),
                    str(rec.get("iupac_name") or ""),
                    str(rec.get("mnemonic") or ""),
                    str(rec.get("sar_notes") or ""),
                    subs_blob,
                ]
            ).lower()
            if kw not in blob:
                continue
        items.append(dict(rec))

    items.sort(
        key=lambda r: (1 if r.get("is_user_corrected") else 0, str(r.get("updated_at") or "")),
        reverse=True,
    )
    return items


def estimate_store_size_kb(store: Any) -> float:
    data = ensure_store(store)
    raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
    return round(len(raw) / 1024.0, 1)


def get_stats(store: Any) -> Dict[str, Any]:
    data = ensure_store(store)
    total = len(data)
    corrected = sum(1 for r in data.values() if isinstance(r, dict) and r.get("is_user_corrected"))
    return {
        "total": total,
        "corrected": corrected,
        "size_kb": estimate_store_size_kb(data),
        "quota_kb": BROWSER_QUOTA_KB,
    }


def get_few_shot_examples(
    store: Any,
    target_drug_name: str,
    target_substructure_names: List[str],
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """從『該使用者自己的瀏覽器筆記』挑選最相關的過去範例，彼此不混用。"""
    target_low = normalize_drug_key(target_drug_name)
    target_stems = {s for s in PHARMACY_STEMS if s in target_low}
    target_subs = {s.strip().lower() for s in target_substructure_names if s}

    corrected_rows = list_drugs(store, only_corrected=True)
    scored: List[Tuple[int, str, Dict[str, Any]]] = []

    for rec in corrected_rows:
        rec_key = normalize_drug_key(str(rec.get("drug_name") or ""))
        if rec_key == target_low:
            continue

        score = 0
        for stem in target_stems:
            if stem in rec_key:
                score += 6

        rec_subs = {str(s.get("name", "")).strip().lower() for s in (rec.get("substructures") or []) if isinstance(s, dict)}
        score += len(target_subs.intersection(rec_subs)) * 2

        if (rec.get("correction_notes") or "").strip():
            score += 2

        scored.append((score, str(rec.get("updated_at") or ""), rec))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [item[2] for item in scored[:limit]]


def export_store_to_json_file(store: Any, output_path: Path) -> Path:
    records = list_drugs(store)
    payload = {
        "app": "MedChem Structure & Mnemonic Notes",
        "version": 2,
        "exported_at": _now_str(),
        "count": len(records),
        "records": records,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def import_json_file_into_store(
    store: Any,
    json_path: Path,
) -> Tuple[Dict[str, Dict[str, Any]], int, int]:
    """將匯出的 JSON 筆記檔合併進該使用者的瀏覽器記憶庫。"""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("records"), list):
        items = raw["records"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("檔案格式不正確，請選擇本系統匯出的 .json 筆記檔。")

    data = ensure_store(store)
    imported = 0
    skipped = 0
    for item in items:
        if not isinstance(item, dict) or not item.get("drug_name"):
            skipped += 1
            continue
        data, _ = save_drug(data, item, is_user_corrected=bool(item.get("is_user_corrected", True)))
        imported += 1
    return data, imported, skipped
