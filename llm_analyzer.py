"""
Google Gemini LLM 分析模組（字根字母聯想、記憶口訣、混合防幻覺子結構補充）

設計重點：
1. LLM **絕不生成化學結構圖**；所有化學結構事實以 PubChem 官方 IUPAC Name 為唯一依據。
2. 接收已由藥化字典比對並向 PubChem 查證的子結構清單，讓 Gemini：
   - 建立「藥名字首 / 字根 / 字尾 / 關鍵字母 ↔ 化學子結構」的精準對應
   - 生成符合台灣藥學系國考風格的記憶口訣與 SAR 重點
   - 若 IUPAC Name 中還有字典沒抓到的重要結構，可額外提出，但後續會由 Python 進行
     「IUPAC 片段驗證 + PubChem CID 查圖驗證」，未通過者自動攔截以防幻覺。
3. 自動注入使用者過去在記憶庫中手動校正過的紀錄（Few-Shot Learning），讓系統越用越貼近使用者習慣。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from medchem_dict import detect_drug_class_by_name
from pubchem_client import (
    DrugPubChemData,
    SubstructureItem,
    fetch_class_scaffold_from_pubchem,
    fetch_substructure_item,
    verify_fragment_in_iupac,
)

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash")


@dataclass
class LLMAnalysisResult:
    substructures: List[SubstructureItem]
    rejected_substructures: List[Dict[str, str]] = field(default_factory=list)
    drug_class: str = ""
    class_common_structure_text: str = ""
    class_common_structure_query: str = ""
    class_common_structure_cid: Optional[int] = None
    class_common_structure_url: str = ""
    class_common_structure_image_path: str = ""
    class_common_structure_source: str = "none"  # 'pubchem' | 'user_upload' | 'none'
    letter_analysis: str = ""
    mnemonic: str = ""
    sar_notes: str = ""
    few_shot_used: List[str] = field(default_factory=list)
    used_llm: bool = False
    warning: str = ""


def _extract_json_object(text: str) -> Dict[str, Any]:
    """安全解析 LLM 回傳的 JSON 文字（容錯處理 markdown code fence）。"""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def _build_few_shot_block(examples: List[Dict[str, Any]]) -> str:
    if not examples:
        return "（目前尚無使用者過去校正過的參考範例）"

    lines: List[str] = []
    for idx, ex in enumerate(examples, start=1):
        sub_names = [f"{s.get('name')} ({s.get('zh_name', '')})" for s in ex.get("substructures", [])]
        lines.append(f"### 使用者校正範例 {idx}：{ex.get('drug_name')}")
        if ex.get("drug_class"):
            lines.append(f"- 藥物類型：{ex.get('drug_class')}")
        if ex.get("class_common_structure_text"):
            lines.append(f"- 同類共通結構說明：{ex.get('class_common_structure_text')[:240]}")
        lines.append(f"- 官方 IUPAC：{ex.get('iupac_name', '')}")
        lines.append(f"- 保留的正確子結構：{', '.join(sub_names)}")
        if ex.get("letter_analysis"):
            lines.append(f"- 使用者偏好的字母/字根拆解：\n{ex.get('letter_analysis')[:500]}")
        if ex.get("mnemonic"):
            lines.append(f"- 使用者偏好的口訣：\n{ex.get('mnemonic')[:350]}")
        if ex.get("correction_notes"):
            lines.append(f"- ⚠️ 使用者特別提醒（請務必遵守、避免再犯）：{ex.get('correction_notes')}")
        lines.append("")
    return "\n".join(lines)


def _build_prompt(
    drug: DrugPubChemData,
    dict_substructures: List[SubstructureItem],
    few_shot_examples: List[Dict[str, Any]],
) -> str:
    verified_lines = []
    for sub in dict_substructures:
        verified_lines.append(
            f"- {sub.name}（{sub.zh_name}）| IUPAC 對應片段：`{sub.matched_fragment}` | CID: {sub.cid}"
        )
    verified_text = "\n".join(verified_lines) if verified_lines else "（字典尚未比對到常見環系，請嚴格從上方 IUPAC Name 中提取）"
    few_shot_text = _build_few_shot_block(few_shot_examples)

    return f"""你是台灣藥學系「藥物化學與藥理學（國考藥理藥化）」的頂尖教學助教，擅長幫助藥學生用「字首字根、英文字母拆解與記憶口訣」精準背誦藥物結構。

【嚴格防幻覺規則（最高優先）】
1. 禁止憑印象猜測或編造任何不存在於以下 PubChem 官方 IUPAC Name 中的化學結構。
2. 你只負責文字分析、字母聯想、口訣生成，以及檢查 IUPAC Name 是否還有字典漏掉的重要結構。
3. 若你要在 additional_substructures 補充子結構，該結構**必須明確出現在下方 IUPAC Name 中**，且 `pubchem_name` 必須是單一標準英文母體化合物名稱（例如 `piperazine`, `pyrrolidine`, `chromone`, `benzothiadiazine`），`iupac_fragment` 必須逐字複製自下方 IUPAC Name。如果字典已完整涵蓋，請回傳空陣列 `[]`。
4. 全程使用繁體中文（台灣藥學系慣用語，如：吡啶、咪唑、磺醯胺、構效關係 SAR、前驅藥），英文藥名與化學名保持正確拼寫。

【目標藥物（來自 PubChem 官方資料庫）】
- 藥物名稱：{drug.drug_name}
- 查詢名稱：{drug.query}
- 常見別名：{", ".join(drug.synonyms[:5]) if drug.synonyms else "無"}
- PubChem CID：{drug.cid}
- 官方 IUPAC Name：{drug.iupac_name}
- 分子式：{drug.molecular_formula}（分子量：{drug.molecular_weight}）

【已由 IUPAC 字典比對並經 PubChem 查證的子結構】
{verified_text}

【使用者過去手動校正過的記憶庫範例（請學習其口訣風格並遵守校正提醒）】
{few_shot_text}

【輸出格式要求】
請**只輸出一個合法 JSON 物件**，不要加入任何多餘說明文字，欄位如下：
{{
  "drug_class": "<此藥物的藥理分類名稱（繁體中文 + 英文，例如：環利尿劑 (Loop Diuretic)、質子幫浦抑制劑 (PPI)、血管收縮素 II 受體阻斷劑 (ARB)）>",
  "class_common_structure_text": "<說明此『藥物類型』的共通核心結構或藥效團特徵（2~4 句繁體中文，幫助學生一次背一整類藥）>",
  "class_common_structure_pubchem_query": "<若此類藥物有『單一、真實存在於 PubChem』的標準共通母體英文化合物名稱（例如 1,4-benzodiazepine、1,4-dihydropyridine、4-quinolone、barbituric acid、phenothiazine、6-aminopenicillanic acid、1,2,4-benzothiadiazine 1,1-dioxide），請填入該標準英文名供程式去 PubChem 抓圖；若此類藥物沒有單一母體結構可代表，請務必填空字串 \"\"，絕對不要捏造名稱！>",
  "substructure_links": {{
    "<已驗證子結構的英文 name，完全對應上方清單>": "<一句精簡說明：藥名中的哪個字首/字根/字母對應到這個結構，若無直接字母對應則寫出分類聯想>"
  }},
  "additional_substructures": [
    {{
      "pubchem_name": "<單一標準英文母體結構名，供 PubChem 查圖>",
      "zh_name": "<繁體中文名稱>",
      "iupac_fragment": "<逐字複製自上方 IUPAC Name 的片段>",
      "letter_link": "<與藥名字母的關聯>",
      "note": "<簡短藥化重點>"
    }}
  ],
  "letter_analysis": "<Markdown 格式：將藥物英文名稱拆成字首/字根/字尾與關鍵字母，逐一對應到上述已驗證的化學結構，清楚標示（例：**Ome**- → methoxy 甲氧基；**-prazole** → **py**ridine + benzimida**zole** + sulfoxide）>",
  "mnemonic": "<1~3 句生動好記、朗朗上口的繁體中文+英文字母諧音記憶口訣，能一眼回推出主骨架與關鍵取代基>",
  "sar_notes": "<Markdown 條列：1) 藥理分類與作用機轉、2) 關鍵構效關係 SAR 或代謝特性、3) 國考常見考點或易混淆同類藥比較>"
}}
"""


def _build_fallback_analysis(drug: DrugPubChemData, substructures: List[SubstructureItem]) -> tuple[str, str, str]:
    """未設定 AI 金鑰時的基礎規則輸出，確保程式仍可單獨查結構圖與拆解運作。"""
    if substructures:
        bullet_lines = [
            f"- **{s.name}（{s.zh_name}）**：對應名稱片段 `{s.matched_fragment}` — {s.note}"
            for s in substructures
        ]
        letter_analysis = (
            f"### {drug.drug_name} 結構重點整理\n"
            f"目前尚未填入 AI 金鑰，以下先列出已比對到的結構零件：\n"
            + "\n".join(bullet_lines)
        )
        sub_tags = " + ".join(f"{s.zh_name or s.name}" for s in substructures[:5])
        mnemonic = f"目前核心結構：{drug.drug_name} = {sub_tags}（填入 AI 金鑰可自動產生口訣，也可直接切到「編輯筆記」自己寫！）"
    else:
        letter_analysis = f"### {drug.drug_name}\n目前字典尚未比對到常見結構，可填入 AI 金鑰讓系統補充，或手動加入小結構。"
        mnemonic = "（填入 AI 金鑰可自動產生口訣，或直接切到「編輯筆記」自己寫）"

    sar_notes = (
        f"- **分子式**：{drug.molecular_formula}（分子量 {drug.molecular_weight}）\n"
        f"- 填入 AI 金鑰後，系統會自動幫您整理字根聯想、記憶口訣與考試重點。"
    )
    return letter_analysis, mnemonic, sar_notes


def analyze_drug_with_gemini(
    drug: DrugPubChemData,
    dict_substructures: List[SubstructureItem],
    few_shot_examples: List[Dict[str, Any]],
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> LLMAnalysisResult:
    """
    呼叫 Google Gemini API 產生文字解析與口訣，並對 LLM 額外提出的子結構做
    「IUPAC 字串 + PubChem CID」雙重驗證以防幻覺。
    """
    resolved_key = ((api_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()).strip('"').strip("'")
    substructures = [SubstructureItem.from_dict(s.to_dict()) for s in dict_substructures]
    few_shot_names = [str(ex.get("drug_name", "")) for ex in few_shot_examples if ex.get("drug_name")]

    # 先從內建常見藥理分類規則偵測藥物類型與共通結構（即使離線或未填 API Key 也能運作）
    class_spec = detect_drug_class_by_name(drug.drug_name) or detect_drug_class_by_name(drug.query)
    fallback_drug_class = class_spec.drug_class if class_spec else ""
    fallback_class_text = class_spec.common_structure_text if class_spec else ""
    fallback_class_query = class_spec.pubchem_query if class_spec else ""

    def _resolve_class_scaffold(query_str: str) -> Dict[str, Any]:
        if not (query_str or "").strip():
            return {
                "found": False,
                "query": "",
                "cid": None,
                "pubchem_url": "",
                "image_path": "",
                "source": "none",
            }
        try:
            return fetch_class_scaffold_from_pubchem(query_str)
        except Exception:
            return {
                "found": False,
                "query": query_str,
                "cid": None,
                "pubchem_url": "",
                "image_path": "",
                "source": "none",
            }

    if not resolved_key:
        letter_analysis, mnemonic, sar_notes = _build_fallback_analysis(drug, substructures)
        scaffold = _resolve_class_scaffold(fallback_class_query)
        return LLMAnalysisResult(
            substructures=substructures,
            drug_class=fallback_drug_class,
            class_common_structure_text=fallback_class_text,
            class_common_structure_query=scaffold["query"] if scaffold["found"] else fallback_class_query,
            class_common_structure_cid=scaffold["cid"],
            class_common_structure_url=scaffold["pubchem_url"],
            class_common_structure_image_path=scaffold["image_path"],
            class_common_structure_source=scaffold["source"],
            letter_analysis=letter_analysis,
            mnemonic=mnemonic,
            sar_notes=sar_notes,
            few_shot_used=few_shot_names,
            used_llm=False,
            warning="目前尚未填入 AI 金鑰：已先為您顯示正確的結構圖、藥物類型與拆解零件。若想讓 AI 自動產生字根聯想與口訣，請在上方填入免費的 Gemini 金鑰（也可直接編輯並儲存自己的筆記）。",
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        letter_analysis, mnemonic, sar_notes = _build_fallback_analysis(drug, substructures)
        scaffold = _resolve_class_scaffold(fallback_class_query)
        return LLMAnalysisResult(
            substructures=substructures,
            drug_class=fallback_drug_class,
            class_common_structure_text=fallback_class_text,
            class_common_structure_query=fallback_class_query,
            class_common_structure_cid=scaffold["cid"],
            class_common_structure_url=scaffold["pubchem_url"],
            class_common_structure_image_path=scaffold["image_path"],
            class_common_structure_source=scaffold["source"],
            letter_analysis=letter_analysis,
            mnemonic=mnemonic,
            sar_notes=sar_notes,
            few_shot_used=few_shot_names,
            used_llm=False,
            warning=f"尚未安裝 `google-genai` 套件（{exc}），請先執行 `pip install -r requirements.txt`。",
        )

    prompt = _build_prompt(drug, substructures, few_shot_examples)

    try:
        # 優先走標準 Google AI Studio 免費端點（generativelanguage.googleapis.com）
        client = genai.Client(api_key=resolved_key)
        target_model = (model_name or DEFAULT_GEMINI_MODEL).strip()
        candidate_models: List[str] = [target_model] + [m for m in FALLBACK_GEMINI_MODELS if m != target_model]

        response = None
        last_exc: Optional[Exception] = None
        for idx, cand_model in enumerate(candidate_models):
            # 對單一模型若遇 503 暫時忙碌，先短暫等待並重試 1 次；仍忙碌就自動換下一個備援模型
            for retry_idx in range(2):
                try:
                    response = client.models.generate_content(
                        model=cand_model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.35,
                        ),
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    err_low = str(exc).lower()
                    is_busy = any(k in err_low for k in ("503", "unavailable", "high demand", "overloaded", "429", "resource_exhausted"))
                    is_not_found = any(k in err_low for k in ("404", "not_found", "no longer available"))

                    if is_busy and retry_idx == 0:
                        time.sleep(1.2)
                        continue
                    if (is_busy or is_not_found) and idx + 1 < len(candidate_models):
                        break  # 換下一個備援模型試試
                    raise

            if response is not None:
                break

        if response is None and last_exc is not None:
            raise last_exc
        raw_text = (response.text if response else "") or ""
    except Exception as exc:
        letter_analysis, mnemonic, sar_notes = _build_fallback_analysis(drug, substructures)
        scaffold = _resolve_class_scaffold(fallback_class_query)
        err_low = str(exc).lower()
        if any(k in err_low for k in ("503", "unavailable", "high demand", "overloaded")):
            friendly_warn = "⏳ Google AI 伺服器目前瞬間塞車（暫時忙碌），已先顯示正確結構圖與拆解零件；請過幾秒後再點一次「🔄 重新用 AI 產生」即可！"
        elif any(k in err_low for k in ("429", "resource_exhausted", "quota")):
            friendly_warn = "⏳ 目前 AI 免費呼叫次數達短時間上限，已先顯示正確結構圖與拆解零件；請稍等一分鐘後再點「🔄 重新用 AI 產生」。"
        else:
            friendly_warn = f"AI 暫時無法回應（已先顯示官方結構圖與字典拆解）：{exc}"
        return LLMAnalysisResult(
            substructures=substructures,
            drug_class=fallback_drug_class,
            class_common_structure_text=fallback_class_text,
            class_common_structure_query=fallback_class_query,
            class_common_structure_cid=scaffold["cid"],
            class_common_structure_url=scaffold["pubchem_url"],
            class_common_structure_image_path=scaffold["image_path"],
            class_common_structure_source=scaffold["source"],
            letter_analysis=letter_analysis,
            mnemonic=mnemonic,
            sar_notes=sar_notes,
            few_shot_used=few_shot_names,
            used_llm=False,
            warning=friendly_warn,
        )

    parsed = _extract_json_object(raw_text)
    if not parsed:
        scaffold = _resolve_class_scaffold(fallback_class_query)
        return LLMAnalysisResult(
            substructures=substructures,
            drug_class=fallback_drug_class,
            class_common_structure_text=fallback_class_text,
            class_common_structure_query=fallback_class_query,
            class_common_structure_cid=scaffold["cid"],
            class_common_structure_url=scaffold["pubchem_url"],
            class_common_structure_image_path=scaffold["image_path"],
            class_common_structure_source=scaffold["source"],
            letter_analysis=raw_text,
            mnemonic="（Gemini 回傳格式非標準 JSON，原始內容已顯示於上方解析區，您可直接編輯後存檔）",
            sar_notes="",
            few_shot_used=few_shot_names,
            used_llm=True,
            warning="Gemini 回傳格式無法解析為 JSON，已保留原始文字。",
        )

    # 1. 將 LLM 產生的字母關聯對應回已驗證的字典子結構
    links_map = parsed.get("substructure_links") or {}
    if isinstance(links_map, dict):
        lower_links = {str(k).strip().lower(): str(v).strip() for k, v in links_map.items()}
        for sub in substructures:
            link = lower_links.get(sub.name.strip().lower())
            if not link:
                # 寬鬆比對前綴
                for k_low, val in lower_links.items():
                    if k_low in sub.name.lower() or sub.name.lower() in k_low:
                        link = val
                        break
            if link:
                sub.letter_link = link

    # 2. 混合防幻覺驗證：檢驗 LLM 額外提出的子結構
    existing_cids = {s.cid for s in substructures if s.cid is not None}
    existing_names = {s.name.strip().lower() for s in substructures}
    rejected: List[Dict[str, str]] = []

    additional = parsed.get("additional_substructures") or []
    if isinstance(additional, list):
        for cand in additional[:5]:  # 最多補充 5 個，避免過多 API 呼叫
            if not isinstance(cand, dict):
                continue
            p_name = str(cand.get("pubchem_name") or "").strip()
            frag = str(cand.get("iupac_fragment") or "").strip()
            zh = str(cand.get("zh_name") or "").strip()
            link = str(cand.get("letter_link") or "").strip()
            note = str(cand.get("note") or "").strip()

            if not p_name or p_name.lower() in existing_names:
                continue

            # 檢查一：是否真的出現在 PubChem 官方 IUPAC Name 中
            if not verify_fragment_in_iupac(drug.iupac_name, frag, p_name):
                rejected.append(
                    {
                        "name": p_name,
                        "reason": f"宣稱片段「{frag or p_name}」未出現在官方 IUPAC Name 中",
                    }
                )
                continue

            # 檢查二：PubChem 是否能查到真實 CID 與 2D 結構圖
            verified_item = fetch_substructure_item(
                name=p_name,
                matched_fragment=frag or p_name,
                source="LLM提取+PubChem驗證",
                zh_name=zh,
                note=note,
                letter_link=link,
            )
            if not verified_item.verified or verified_item.cid is None:
                rejected.append(
                    {
                        "name": p_name,
                        "reason": "PubChem 查無對應結構圖（可能為非標準命名）",
                    }
                )
                continue

            if verified_item.cid in existing_cids or verified_item.cid == drug.cid:
                continue

            existing_cids.add(verified_item.cid)
            existing_names.add(verified_item.name.lower())
            substructures.append(verified_item)

    # 3. 藥物類型與同類藥共通結構（嚴格向 PubChem 查證，查無 CID 則絕不放圖）
    final_drug_class = str(parsed.get("drug_class") or "").strip() or fallback_drug_class
    final_class_text = str(parsed.get("class_common_structure_text") or "").strip() or fallback_class_text
    llm_class_query = str(parsed.get("class_common_structure_pubchem_query") or "").strip()

    # 優先使用內建規則已驗證的 query，其次用 LLM 提供的 query；皆須實際向 PubChem 查到 CID 才顯示圖
    scaffold = _resolve_class_scaffold(llm_class_query) if llm_class_query else {"found": False, "query": "", "cid": None, "pubchem_url": "", "image_path": "", "source": "none"}
    if not scaffold["found"] and fallback_class_query:
        scaffold = _resolve_class_scaffold(fallback_class_query)

    return LLMAnalysisResult(
        substructures=substructures,
        rejected_substructures=rejected,
        drug_class=final_drug_class,
        class_common_structure_text=final_class_text,
        class_common_structure_query=scaffold["query"] if scaffold["found"] else (llm_class_query or fallback_class_query),
        class_common_structure_cid=scaffold["cid"],
        class_common_structure_url=scaffold["pubchem_url"],
        class_common_structure_image_path=scaffold["image_path"],
        class_common_structure_source=scaffold["source"],
        letter_analysis=str(parsed.get("letter_analysis") or "").strip(),
        mnemonic=str(parsed.get("mnemonic") or "").strip(),
        sar_notes=str(parsed.get("sar_notes") or "").strip(),
        few_shot_used=few_shot_names,
        used_llm=True,
        warning="",
    )
