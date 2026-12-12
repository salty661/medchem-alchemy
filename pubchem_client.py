"""
PubChem PUG REST API 客戶端與防幻覺驗證模組

核心職責：
1. 從 PubChem PUG REST API 抓取藥物的真實 CID、官方 IUPAC Name、分子式、分子量、SMILES 與 2D 結構 PNG 圖。
2. 針對每個拆解出的子結構（無論來自 IUPAC 字典、LLM 提取或使用者手動新增），
   逐一向 PubChem 驗證並抓取真實 2D 結構圖，並快取於本地 cache/images/。
3. 針對 LLM 額外提出的子結構，同時進行「IUPAC 字串比對 + PubChem CID 查證」雙重防呆。
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import requests

from medchem_dict import detect_substructures_from_iupac, find_spec_by_name

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache" / "images"
REQUEST_TIMEOUT = 15

# PubChem 建議每秒不超過 5 次請求，使用簡易節流避免 503 Busy
_last_request_ts = 0.0


def _polite_get(url: str, params: Optional[Dict[str, Any]] = None, retries: int = 3) -> requests.Response:
    global _last_request_ts
    headers = {"User-Agent": "MedChemMnemonicHelper/1.0 (PharmacyStudyApp)"}
    last_err: Optional[Exception] = None

    for attempt in range(retries):
        elapsed = time.time() - _last_request_ts
        if elapsed < 0.22:
            time.sleep(0.22 - elapsed)
        _last_request_ts = time.time()

        try:
            resp = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
            if resp.status_code in (429, 503):
                time.sleep(0.6 * (attempt + 1))
                continue
            return resp
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))

    if last_err:
        raise last_err
    raise RuntimeError(f"PubChem 請求失敗：{url}")


@dataclass
class SubstructureItem:
    name: str  # 英文結構名（用於 PubChem 查圖）
    zh_name: str = ""  # 中文名稱
    category: str = ""  # 分類
    cid: Optional[int] = None
    matched_fragment: str = ""  # 在 IUPAC Name 中實際對應到的片段
    source: str = "IUPAC字典+PubChem驗證"
    verified: bool = False
    image_path: str = ""
    pubchem_url: str = ""
    note: str = ""  # 藥化備註
    letter_link: str = ""  # 與藥名字母的關聯

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubstructureItem":
        return cls(
            name=str(data.get("name", "")),
            zh_name=str(data.get("zh_name", "")),
            category=str(data.get("category", "")),
            cid=data.get("cid"),
            matched_fragment=str(data.get("matched_fragment", "")),
            source=str(data.get("source", "")),
            verified=bool(data.get("verified", False)),
            image_path=str(data.get("image_path", "")),
            pubchem_url=str(data.get("pubchem_url", "")),
            note=str(data.get("note", "")),
            letter_link=str(data.get("letter_link", "")),
        )


@dataclass
class DrugPubChemData:
    query: str
    drug_name: str
    cid: int
    iupac_name: str
    molecular_formula: str
    molecular_weight: str
    smiles: str
    main_image_path: str
    pubchem_url: str
    synonyms: List[str] = field(default_factory=list)


def ensure_cache_dir(cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def download_pubchem_png(cid: int, size: str = "500x500", suffix: str = "", cache_dir: Path = DEFAULT_CACHE_DIR) -> str:
    """從 PubChem 下載指定 CID 的 2D 結構 PNG 並快取於本地。"""
    ensure_cache_dir(cache_dir)
    tag = f"_{suffix}" if suffix else ""
    img_path = cache_dir / f"cid_{cid}{tag}.png"
    if img_path.exists() and img_path.stat().st_size > 200:
        return str(img_path)

    url = f"{PUBCHEM_BASE}/compound/cid/{cid}/PNG"
    resp = _polite_get(url, params={"image_size": size})
    if resp.status_code == 200 and resp.content:
        img_path.write_bytes(resp.content)
        return str(img_path)
    return ""


def _resolve_cid_by_name(name: str) -> Optional[int]:
    """透過化合物英文名查詢 PubChem CID。"""
    cleaned = name.strip()
    if not cleaned:
        return None
    encoded = quote(cleaned, safe="")
    url = f"{PUBCHEM_BASE}/compound/name/{encoded}/cids/JSON"
    resp = _polite_get(url)
    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
        cids = data.get("IdentifierList", {}).get("CID", [])
        if cids:
            return int(cids[0])
    except Exception:
        return None
    return None


def _fetch_properties_by_cid(cid: int) -> Dict[str, Any]:
    """抓取指定 CID 的 IUPACName、分子式、分子量、SMILES 與 Title。"""
    props = "IUPACName,MolecularFormula,MolecularWeight,ConnectivitySMILES,IsomericSMILES,Title"
    url = f"{PUBCHEM_BASE}/compound/cid/{cid}/property/{props}/JSON"
    resp = _polite_get(url)
    if resp.status_code != 200:
        # 備援：若 PubChem 屬性欄位名稱變動，改抓最基本欄位
        fallback_props = "IUPACName,MolecularFormula,MolecularWeight,Title"
        resp = _polite_get(f"{PUBCHEM_BASE}/compound/cid/{cid}/property/{fallback_props}/JSON")
        if resp.status_code != 200:
            return {}
    try:
        rows = resp.json().get("PropertyTable", {}).get("Properties", [])
        return rows[0] if rows else {}
    except Exception:
        return {}


def _fetch_top_synonyms(cid: int, limit: int = 6) -> List[str]:
    url = f"{PUBCHEM_BASE}/compound/cid/{cid}/synonyms/JSON"
    resp = _polite_get(url)
    if resp.status_code != 200:
        return []
    try:
        info = resp.json().get("InformationList", {}).get("Information", [])
        if info and "Synonym" in info[0]:
            return [str(s) for s in info[0]["Synonym"][:limit]]
    except Exception:
        return []
    return []


def fetch_drug_info(query: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> DrugPubChemData:
    """
    根據藥物名稱（或純數字 CID）向 PubChem 查詢主結構圖與官方化學資訊。
    """
    cleaned = (query or "").strip()
    if not cleaned:
        raise ValueError("請輸入藥物名稱（例如 Omeprazole、Atorvastatin、Losartan）或 PubChem CID。")

    cid: Optional[int] = None
    if cleaned.isdigit():
        cid = int(cleaned)
    else:
        cid = _resolve_cid_by_name(cleaned)
        # 若找不到，嘗試移除常見鹽類字尾再試一次
        if cid is None:
            salt_stripped = re.sub(
                r"\b(hydrochloride|hcl|sodium|potassium|calcium|maleate|mesylate|tartrate|sulfate|citrate|acetate|besylate|fumarate|phosphate)\b",
                "",
                cleaned,
                flags=re.IGNORECASE,
            ).strip()
            if salt_stripped and salt_stripped.lower() != cleaned.lower():
                cid = _resolve_cid_by_name(salt_stripped)

    if cid is None:
        raise ValueError(
            f"在 PubChem 找不到「{cleaned}」。請確認英文學名拼字（例如 Omeprazole、Ciprofloxacin），或直接輸入 PubChem CID。"
        )

    props = _fetch_properties_by_cid(cid)
    title = str(props.get("Title") or cleaned).strip()
    iupac_name = str(props.get("IUPACName") or "").strip()
    formula = str(props.get("MolecularFormula") or "").strip()
    weight = str(props.get("MolecularWeight") or "").strip()
    smiles = str(
        props.get("IsomericSMILES")
        or props.get("CanonicalSMILES")
        or props.get("ConnectivitySMILES")
        or props.get("SMILES")
        or ""
    ).strip()

    main_image_path = download_pubchem_png(cid, size="500x500", suffix="main", cache_dir=cache_dir)
    synonyms = _fetch_top_synonyms(cid, limit=6)
    pubchem_url = f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}"

    return DrugPubChemData(
        query=cleaned,
        drug_name=title,
        cid=cid,
        iupac_name=iupac_name,
        molecular_formula=formula,
        molecular_weight=weight,
        smiles=smiles,
        main_image_path=main_image_path,
        pubchem_url=pubchem_url,
        synonyms=synonyms,
    )


def fetch_substructure_item(
    name: str,
    matched_fragment: str = "",
    source: str = "使用者手動新增",
    zh_name: str = "",
    category: str = "",
    note: str = "",
    letter_link: str = "",
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> SubstructureItem:
    """
    向 PubChem 查證單一子結構並下載 2D 結構圖。
    """
    spec = find_spec_by_name(name)
    query_name = spec.pubchem_query if spec else name.strip()
    display_name = spec.display_name if spec else name.strip()
    final_zh = zh_name or (spec.zh_name if spec else "")
    final_cat = category or (spec.category if spec else "子結構")
    final_note = note or (spec.medchem_note if spec else "")

    cid = _resolve_cid_by_name(query_name)
    if cid is None and query_name != name.strip():
        cid = _resolve_cid_by_name(name.strip())

    if cid is None:
        return SubstructureItem(
            name=display_name,
            zh_name=final_zh,
            category=final_cat,
            cid=None,
            matched_fragment=matched_fragment,
            source=f"{source}（PubChem 查無此結構）",
            verified=False,
            image_path="",
            pubchem_url="",
            note=final_note,
            letter_link=letter_link,
        )

    img_path = download_pubchem_png(cid, size="300x300", suffix="sub", cache_dir=cache_dir)
    return SubstructureItem(
        name=display_name,
        zh_name=final_zh,
        category=final_cat,
        cid=cid,
        matched_fragment=matched_fragment,
        source=source,
        verified=True,
        image_path=img_path,
        pubchem_url=f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
        note=final_note,
        letter_link=letter_link,
    )


def extract_verified_substructures_from_iupac(
    iupac_name: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> List[SubstructureItem]:
    """
    第一步防呆拆解：從 PubChem 官方 IUPAC Name 用藥化字典比對出所有環系與官能基，
    再逐一向 PubChem 抓取真實 CID 與 2D 結構圖。
    """
    matches = detect_substructures_from_iupac(iupac_name)
    items: List[SubstructureItem] = []
    seen_cids: set[int] = set()

    for spec, fragment in matches:
        item = fetch_substructure_item(
            name=spec.pubchem_query,
            matched_fragment=fragment,
            source="IUPAC字典+PubChem驗證",
            zh_name=spec.zh_name,
            category=spec.category,
            note=spec.medchem_note,
            cache_dir=cache_dir,
        )
        # 保留字典可讀名稱
        item.name = spec.display_name
        if item.verified and item.cid is not None:
            if item.cid not in seen_cids:
                seen_cids.add(item.cid)
                items.append(item)
        else:
            items.append(item)

    return items


def verify_fragment_in_iupac(iupac_name: str, fragment: str, candidate_name: str) -> bool:
    """
    檢查 LLM 宣稱的結構片段是否真的出現在 PubChem 的 IUPAC Name 中（防止 AI 憑空捏造）。
    """
    if not iupac_name:
        return False
    iupac_low = iupac_name.lower()

    if fragment and len(fragment.strip()) >= 3:
        if fragment.strip().lower() in iupac_low:
            return True

    # 嘗試用候選結構的詞幹前綴檢查（如 pyridine -> pyridin）
    stem = re.sub(r"[^a-z]", "", candidate_name.lower())
    if len(stem) >= 5 and stem[:-1] in iupac_low:
        return True
    if len(stem) >= 4 and stem in iupac_low:
        return True

    return False


def fetch_class_scaffold_from_pubchem(
    query: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Dict[str, Any]:
    """
    查詢同類藥物共通結構（Class Scaffold）的 PubChem 真實 2D 圖。
    嚴格規則：必須在 PubChem 查得到真實 CID 且下載到 PNG 才回傳圖片；
    查不到就回傳 source='none'、image_path=''（絕不自行生成圖片）。
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return {
            "found": False,
            "query": "",
            "cid": None,
            "pubchem_url": "",
            "image_path": "",
            "source": "none",
        }

    cid = int(cleaned) if cleaned.isdigit() else _resolve_cid_by_name(cleaned)
    if cid is None:
        return {
            "found": False,
            "query": cleaned,
            "cid": None,
            "pubchem_url": "",
            "image_path": "",
            "source": "none",
        }

    img_path = download_pubchem_png(cid, size="360x360", suffix="class", cache_dir=cache_dir)
    if not img_path:
        return {
            "found": False,
            "query": cleaned,
            "cid": None,
            "pubchem_url": "",
            "image_path": "",
            "source": "none",
        }

    return {
        "found": True,
        "query": cleaned,
        "cid": cid,
        "pubchem_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
        "image_path": img_path,
        "source": "pubchem",
    }


def ensure_local_images_exist(record_dict: Dict[str, Any], cache_dir: Path = DEFAULT_CACHE_DIR) -> Dict[str, Any]:
    """
    匯入 JSON 或跨電腦開啟記憶庫時，若本地圖片快取不存在，自動根據 CID 從 PubChem 補抓。
    """
    cid = record_dict.get("cid")
    main_path = record_dict.get("main_image_path", "")
    if cid and (not main_path or not os.path.exists(main_path)):
        try:
            record_dict["main_image_path"] = download_pubchem_png(int(cid), size="500x500", suffix="main", cache_dir=cache_dir)
        except Exception:
            pass

    # 同類共通結構圖（僅在來源為 pubchem 且本地檔遺失時自動依 CID 補抓）
    cls_source = str(record_dict.get("class_common_structure_source") or "none")
    cls_cid = record_dict.get("class_common_structure_cid")
    cls_path = str(record_dict.get("class_common_structure_image_path") or "")
    if cls_source == "pubchem" and cls_cid and (not cls_path or not os.path.exists(cls_path)):
        try:
            record_dict["class_common_structure_image_path"] = download_pubchem_png(
                int(cls_cid), size="360x360", suffix="class", cache_dir=cache_dir
            )
        except Exception:
            pass

    subs = record_dict.get("substructures") or []
    for sub in subs:
        sub_cid = sub.get("cid")
        sub_path = sub.get("image_path", "")
        if sub_cid and (not sub_path or not os.path.exists(sub_path)):
            try:
                sub["image_path"] = download_pubchem_png(int(sub_cid), size="300x300", suffix="sub", cache_dir=cache_dir)
            except Exception:
                pass
    return record_dict
