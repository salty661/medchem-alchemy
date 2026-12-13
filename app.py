"""
🔬 結構不靠通靈：藥學生的分子拆解煉金術

功能特色：
- 自動從 PubChem 抓出正確 2D 結構圖與拆解零件圖（絕不由 AI 亂畫）
- 顯示藥物類型與同類藥共通結構（僅放 PubChem 查得到的圖，查無就純文字；也可自己上傳圖片）
- 結合 Google Gemini 產生字根聯想、記憶口訣與考試重點
- 每台電腦各自的瀏覽器獨立保存個人筆記與壓縮圖片（不同人完全互不影響），支援匯出與匯入筆記檔
- 支援本機執行與免費部署到 Hugging Face Spaces 公開分享連結
"""

from __future__ import annotations

import base64
import html
import mimetypes
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
from dotenv import load_dotenv

import browser_store
from llm_analyzer import DEFAULT_GEMINI_MODEL, analyze_drug_with_gemini
from medchem_dict import MEDCHEM_SUBSTRUCTURES, find_spec_by_name
from pubchem_client import (
    ensure_local_images_exist,
    extract_verified_substructures_from_iupac,
    fetch_class_scaffold_from_pubchem,
    fetch_drug_info,
    fetch_substructure_item,
)

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
EXPORT_DIR = Path(tempfile.gettempdir()) / "medchem_exports"

# 固定加密鹽值：確保網站休眠或重新啟動後，每台電腦瀏覽器裡原本存的筆記依然能正常讀取
BROWSER_STATE_SECRET = os.getenv("BROWSER_STATE_SECRET", "medchem_alchemy_browser_key_2026")
BROWSER_STORAGE_KEY = "medchem_alchemy_notes_v1"

QUICK_EXAMPLES = [
    "Furosemide",
    "Hydrochlorothiazide",
    "Omeprazole",
    "Losartan",
    "Ciprofloxacin",
    "Diazepam",
    "Atorvastatin",
    "Metformin",
    "Warfarin",
]

# 強制鎖定明亮簡約淺色模式 + 全螢幕點擊圖片放大燈箱（Lightbox）
FORCE_LIGHT_HEAD = """
<script>
(function() {
  function enforceLight() {
    document.documentElement.classList.remove('dark');
    if (document.body) document.body.classList.remove('dark');
  }
  enforceLight();
  document.addEventListener('DOMContentLoaded', enforceLight);
  const obs = new MutationObserver(enforceLight);
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  window.addEventListener('load', () => {
    enforceLight();
    if (document.body) {
      obs.observe(document.body, { attributes: true, attributeFilter: ['class'] });
    }
  });

  // 點擊圖片全螢幕放大檢視（支援再次點擊切換 150% 局部放大）
  function ensureLightbox() {
    let lb = document.getElementById('medchem-lightbox');
    if (lb) return lb;
    lb = document.createElement('div');
    lb.id = 'medchem-lightbox';
    lb.style.cssText = 'display:none;position:fixed;inset:0;z-index:999999;background:rgba(15,23,42,0.86);backdrop-filter:blur(3px);align-items:center;justify-content:center;flex-direction:column;padding:20px;box-sizing:border-box;overflow:auto;';
    lb.innerHTML = `
      <div style="position:fixed;top:16px;right:20px;display:flex;gap:10px;z-index:1000001;">
        <button id="medchem-lb-zoom" type="button" style="background:#ffffff;color:#0f172a;border:1px solid #cbd5e1;border-radius:8px;padding:7px 14px;font-size:14px;font-weight:700;cursor:pointer;">🔍 放大 150%</button>
        <button id="medchem-lb-close" type="button" style="background:#ffffff;color:#0f172a;border:1px solid #cbd5e1;border-radius:8px;padding:7px 14px;font-size:14px;font-weight:700;cursor:pointer;">✕ 關閉</button>
      </div>
      <img id="medchem-lb-img" src="" alt="" style="max-width:94vw;max-height:86vh;object-fit:contain;background:#ffffff;border-radius:10px;box-shadow:0 12px 40px rgba(0,0,0,0.45);cursor:zoom-in;transition:transform 0.15s ease;" />
      <div id="medchem-lb-cap" style="margin-top:12px;color:#f8fafc;font-size:15px;font-weight:600;text-align:center;max-width:90vw;"></div>
    `;
    document.body.appendChild(lb);

    let zoomed = false;
    const imgEl = lb.querySelector('#medchem-lb-img');
    const zoomBtn = lb.querySelector('#medchem-lb-zoom');
    const closeBtn = lb.querySelector('#medchem-lb-close');

    function setZoom(flag) {
      zoomed = flag;
      if (zoomed) {
        imgEl.style.maxWidth = 'none';
        imgEl.style.maxHeight = 'none';
        imgEl.style.width = '145vw';
        imgEl.style.cursor = 'zoom-out';
        zoomBtn.textContent = '🔎 符合視窗';
      } else {
        imgEl.style.width = 'auto';
        imgEl.style.maxWidth = '94vw';
        imgEl.style.maxHeight = '86vh';
        imgEl.style.cursor = 'zoom-in';
        zoomBtn.textContent = '🔍 放大 150%';
      }
    }

    function closeLb() {
      lb.style.display = 'none';
      setZoom(false);
    }

    zoomBtn.addEventListener('click', (e) => { e.stopPropagation(); setZoom(!zoomed); });
    imgEl.addEventListener('click', (e) => { e.stopPropagation(); setZoom(!zoomed); });
    closeBtn.addEventListener('click', (e) => { e.stopPropagation(); closeLb(); });
    lb.addEventListener('click', (e) => { if (e.target === lb) closeLb(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && lb.style.display === 'flex') closeLb(); });

    lb._open = function(src, cap) {
      setZoom(false);
      imgEl.src = src;
      lb.querySelector('#medchem-lb-cap').textContent = cap || '';
      lb.style.display = 'flex';
      lb.scrollTop = 0;
      lb.scrollLeft = 0;
    };
    return lb;
  }

  document.addEventListener('click', (e) => {
    const target = e.target && e.target.closest ? e.target.closest('img.zoomable-img') : null;
    if (!target) return;
    const lb = ensureLightbox();
    lb._open(target.src, target.getAttribute('alt') || '');
  });
})();
</script>
"""

CUSTOM_CSS = """
:root, body, .dark, .gradio-container {
    color-scheme: light !important;
    --body-background-fill: #f8fafc !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #f8fafc !important;
    --block-background-fill: #ffffff !important;
    --block-border-color: #e2e8f0 !important;
    --border-color-primary: #e2e8f0 !important;
    --body-text-color: #1e293b !important;
    --body-text-color-subdued: #475569 !important;
    --block-label-text-color: #334155 !important;
    --block-title-text-color: #0f172a !important;
    --input-background-fill: #ffffff !important;
    --input-border-color: #cbd5e1 !important;
    --button-secondary-background-fill: #f1f5f9 !important;
    --button-secondary-text-color: #1e293b !important;
    --button-secondary-border-color: #cbd5e1 !important;
}
body {
    background-color: #f8fafc !important;
    color: #1e293b !important;
}
.gradio-container {
    max-width: 1320px !important;
    margin: 0 auto !important;
    background-color: #f8fafc !important;
    font-family: "Noto Sans TC", "Microsoft JhengHei", system-ui, -apple-system, sans-serif !important;
}

/* 統一明亮簡約頁首 */
.hero-banner {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-left: 5px solid #3b82f6 !important;
    padding: 20px 24px !important;
    border-radius: 14px !important;
    margin-bottom: 14px !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
}
.hero-banner h1 {
    margin: 0 0 8px 0 !important;
    font-size: 1.55rem !important;
    font-weight: 800 !important;
    color: #0f172a !important;
    letter-spacing: 0.2px !important;
}
.hero-banner p, .hero-banner b, .hero-banner strong {
    margin: 0 !important;
    font-size: 0.95rem !important;
    color: #475569 !important;
    line-height: 1.65 !important;
}
.hero-banner b, .hero-banner strong {
    color: #0f172a !important;
}

/* 藥物類型與共通結構卡片：與全站一致的簡約純白風 */
.class-card {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 14px !important;
    padding: 18px 20px !important;
    margin-bottom: 10px !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
    display: flex !important;
    gap: 20px !important;
    align-items: center !important;
    justify-content: space-between !important;
    flex-wrap: wrap !important;
}
.class-card, .class-card div, .class-card span, .class-card p, .class-card b, .class-card strong {
    color: #1e293b !important;
}
.class-card-body {
    flex: 1 1 380px;
    min-width: 260px;
}
.class-pill {
    display: inline-block;
    background: #eff6ff !important;
    border: 1px solid #dbeafe !important;
    color: #1d4ed8 !important;
    font-size: 0.92rem !important;
    font-weight: 700 !important;
    padding: 4px 12px !important;
    border-radius: 999px !important;
    margin-bottom: 10px !important;
}
.class-section-label {
    font-size: 0.86rem !important;
    font-weight: 700 !important;
    color: #334155 !important;
    margin-top: 2px !important;
}
.class-desc {
    font-size: 0.95rem !important;
    color: #1e293b !important;
    line-height: 1.65 !important;
    margin-top: 4px !important;
}
.class-meta {
    margin-top: 10px !important;
    font-size: 0.82rem !important;
    color: #64748b !important;
}
.class-img-box {
    flex: 0 0 220px;
    background: #f8fafc !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 12px !important;
    padding: 10px !important;
    text-align: center !important;
}
.class-img-box img {
    max-width: 200px;
    max-height: 165px;
    object-fit: contain;
    border-radius: 6px;
    background: #ffffff;
}
.class-img-caption {
    margin-top: 6px !important;
    font-size: 0.8rem !important;
    color: #334155 !important;
    line-height: 1.4 !important;
}

/* 主藥物資訊卡片 */
.info-card {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 14px !important;
    padding: 16px 18px !important;
    line-height: 1.7 !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
}
.info-card, .info-card div, .info-card p, .info-card span, .info-card summary {
    color: #334155 !important;
}
.info-card h3, .info-card b, .info-card strong {
    color: #0f172a !important;
}
.info-card h3 {
    margin: 0 0 8px 0 !important;
    font-size: 1.15rem !important;
    font-weight: 700 !important;
}
.iupac-box {
    background: #f8fafc !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 8px !important;
    padding: 10px 12px !important;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
    font-size: 0.86rem !important;
    word-break: break-word !important;
    margin-top: 6px !important;
    color: #1e293b !important;
}
.iupac-mark {
    background: #fef3c7 !important;
    color: #78350f !important;
    padding: 1px 5px !important;
    border-radius: 4px !important;
    font-weight: 700 !important;
}

/* 拆解子結構卡片網格 */
.sub-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(228px, 1fr));
    gap: 12px;
    margin-top: 6px;
}
.sub-card {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 12px !important;
    padding: 14px !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
}
.sub-card, .sub-card div, .sub-card p, .sub-card span {
    color: #334155 !important;
}
.sub-card b, .sub-card strong {
    color: #0f172a !important;
    font-weight: 700 !important;
}
.sub-img-wrap {
    background: #ffffff !important;
    border: 1px solid #f1f5f9 !important;
    border-radius: 8px !important;
    height: 150px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    overflow: hidden !important;
}
.sub-img-wrap img {
    max-width: 100%;
    max-height: 144px;
    object-fit: contain;
}
.sub-title {
    font-weight: 700 !important;
    font-size: 0.96rem !important;
    color: #0f172a !important;
    line-height: 1.35 !important;
}
.sub-zh {
    color: #475569 !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
}
.badge {
    display: inline-block;
    padding: 2px 8px !important;
    border-radius: 999px !important;
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    margin-right: 4px !important;
    margin-bottom: 3px !important;
}
.badge-dict { background: #f0fdf4 !important; color: #166534 !important; border: 1px solid #dcfce7 !important; }
.badge-llm { background: #eff6ff !important; color: #1e40af !important; border: 1px solid #dbeafe !important; }
.badge-manual { background: #f5f3ff !important; color: #5b21b6 !important; border: 1px solid #ede9fe !important; }
.badge-warn { background: #fef2f2 !important; color: #991b1b !important; border: 1px solid #fee2e2 !important; }
.badge-frag { background: #f8fafc !important; color: #334155 !important; border: 1px solid #e2e8f0 !important; font-family: monospace !important; }

.sub-link-box {
    background: #f8fafc !important;
    border-left: 3px solid #3b82f6 !important;
    padding: 7px 9px !important;
    border-radius: 4px !important;
    font-size: 0.84rem !important;
    color: #1e293b !important;
    line-height: 1.5 !important;
}
.sub-note {
    font-size: 0.82rem !important;
    color: #334155 !important;
    line-height: 1.5 !important;
}

/* 筆記附圖區：寬版清晰大圖卡片 + 點擊可全螢幕放大 */
.note-img-section-title {
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    color: #0f172a !important;
    margin: 16px 0 8px 0 !important;
}
.note-img-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 18px;
    margin-top: 8px;
}
.note-img-grid.compact {
    grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
    gap: 14px;
}
.note-img-card {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 12px !important;
    padding: 16px !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 10px !important;
}
.note-img-card img {
    width: 100%;
    max-height: 680px;
    object-fit: contain;
    border-radius: 8px;
    background: #ffffff;
    border: 1px solid #f1f5f9;
}
.note-img-grid.compact .note-img-card img {
    max-height: 360px;
}
.zoomable-img {
    cursor: zoom-in !important;
    transition: opacity 0.15s ease;
}
.zoomable-img:hover {
    opacity: 0.94;
}
.note-img-caption {
    font-size: 0.92rem !important;
    color: #1e293b !important;
    line-height: 1.5 !important;
    word-break: break-word !important;
    display: flex !important;
    justify-content: space-between !important;
    align-items: center !important;
    flex-wrap: wrap !important;
    gap: 8px !important;
}
.note-img-caption b {
    color: #0f172a !important;
}
.zoom-hint {
    font-size: 0.78rem !important;
    color: #64748b !important;
}
.note-img-empty {
    background: #f8fafc !important;
    border: 1px dashed #cbd5e1 !important;
    border-radius: 10px !important;
    padding: 16px !important;
    text-align: center !important;
    font-size: 0.88rem !important;
    color: #64748b !important;
    margin-top: 6px !important;
}

/* 狀態提示條：柔和淺底 + 深色清晰字體 */
.status-pill {
    padding: 11px 15px !important;
    border-radius: 10px !important;
    font-size: 0.9rem !important;
    line-height: 1.6 !important;
    margin-bottom: 8px !important;
}
.status-pill, .status-pill b, .status-pill strong {
    color: #1e293b !important;
}
.status-memory { background: #f0fdf4 !important; border: 1px solid #bbf7d0 !important; }
.status-live { background: #f8fafc !important; border: 1px solid #cbd5e1 !important; }
.status-warn { background: #fffbeb !important; border: 1px solid #fde68a !important; }
.status-err { background: #fef2f2 !important; border: 1px solid #fecaca !important; }
.ext-link {
    color: #2563eb !important;
    font-weight: 600 !important;
    text-decoration: none !important;
}
.ext-link:hover {
    text-decoration: underline !important;
}
"""


def _img_to_data_uri(image_path: str) -> str:
    if not image_path or not os.path.exists(image_path):
        return ""
    try:
        mime_type, _ = mimetypes.guess_type(image_path)
        if not mime_type or not mime_type.startswith("image/"):
            mime_type = "image/png"
        raw = Path(image_path).read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:{mime_type};base64,{b64}"
    except Exception:
        return ""


def _highlight_iupac_html(iupac_name: str, substructures: List[Dict[str, Any]]) -> str:
    """在官方化學名中把拆解出的結構片段標上淺黃色，方便對照。"""
    if not iupac_name:
        return "<em>（資料庫未提供化學名稱）</em>"

    fragments = sorted(
        {
            str(s.get("matched_fragment") or "").strip()
            for s in substructures
            if len(str(s.get("matched_fragment") or "").strip()) >= 3
        },
        key=len,
        reverse=True,
    )
    if not fragments:
        return html.escape(iupac_name)

    pattern = re.compile("|".join(re.escape(f) for f in fragments), flags=re.IGNORECASE)
    parts: List[str] = []
    last_idx = 0
    for m in pattern.finditer(iupac_name):
        parts.append(html.escape(iupac_name[last_idx : m.start()]))
        parts.append(f'<span class="iupac-mark">{html.escape(m.group(0))}</span>')
        last_idx = m.end()
    parts.append(html.escape(iupac_name[last_idx:]))
    return "".join(parts)


def render_class_card_html(record: Optional[Dict[str, Any]]) -> str:
    """呈現「藥物類型 + 同類藥共通結構（文字 / 官方圖 / 自訂上傳圖）」。"""
    if not record:
        return """
        <div class="class-card">
            <div class="class-card-body">
                <span class="class-pill">🏷️ 藥物類型與共通結構</span>
                <div class="class-desc">
                    查詢藥物後，這裡會顯示它屬於哪一類藥（例如利尿劑、胃藥、降血壓藥），以及這類藥共同擁有的結構特徵。<br/>
                    圖片只會放官方資料庫查得到的真實結構（查不到就不放圖）；您也可以隨時修改文字，或放上自己的講義與手繪圖片。
                </div>
            </div>
        </div>
        """

    drug_class = str(record.get("drug_class") or "").strip()
    class_text = str(record.get("class_common_structure_text") or "").strip()
    class_query = str(record.get("class_common_structure_query") or "").strip()
    class_cid = record.get("class_common_structure_cid")
    class_url = str(record.get("class_common_structure_url") or (f"https://pubchem.ncbi.nlm.nih.gov/compound/{class_cid}" if class_cid else ""))
    class_img = str(record.get("class_common_structure_image_path") or "")
    class_img_data = str(record.get("class_common_structure_image_data") or "")
    class_source = str(record.get("class_common_structure_source") or "none")

    pill_text = f"🏷️ 藥物類型：{html.escape(drug_class)}" if drug_class else "🏷️ 藥物類型：尚未填寫（可點下方編輯）"
    desc_html = (
        html.escape(class_text).replace("\n", "<br/>")
        if class_text
        else '<span style="color:#64748b !important;">尚未填寫共通結構說明，可點下方自由補充。</span>'
    )

    if class_source == "user_upload":
        data_uri = class_img_data if class_img_data.startswith("data:image/") else _img_to_data_uri(class_img)
    elif class_source == "pubchem":
        data_uri = _img_to_data_uri(class_img)
    else:
        data_uri = ""

    if data_uri and class_source == "pubchem":
        cid_link = (
            f'<a class="ext-link" href="{html.escape(class_url)}" target="_blank">PubChem 原圖 ↗</a>'
            if class_cid
            else ""
        )
        img_block = f"""
        <div class="class-img-box">
            <img class="zoomable-img" src="{data_uri}" alt="共通結構圖：{html.escape(class_query)}" />
            <div class="class-img-caption">
                <span class="badge badge-dict">官方共通結構圖</span><br/>
                <b>{html.escape(class_query)}</b><br/>{cid_link}
            </div>
        </div>
        """
        meta_note = "此圖來自 PubChem 官方資料庫（點圖可放大）；想換成自己的講義或手繪圖，可點下方「修改藥物類型或上傳圖片」。"
    elif data_uri and class_source == "user_upload":
        img_block = f"""
        <div class="class-img-box">
            <img class="zoomable-img" src="{data_uri}" alt="自訂共通結構圖" />
            <div class="class-img-caption">
                <span class="badge badge-manual">我的自訂圖片</span><br/>
                <span class="zoom-hint">🔍 點圖可放大</span>
            </div>
        </div>
        """
        meta_note = "目前顯示您自己放上去的圖片（按最下方的「💾 儲存我的筆記」就會存在這台電腦的瀏覽器裡）。"
    else:
        img_block = ""
        meta_note = "這類藥物目前以純文字呈現共通結構（官方資料庫沒有對應的單一圖示，系統不會自行畫假圖；您也可以在下方自己放圖片）。"

    return f"""
    <div class="class-card">
        <div class="class-card-body">
            <span class="class-pill">{pill_text}</span>
            <div class="class-section-label">同類藥物的共通結構：</div>
            <div class="class-desc">{desc_html}</div>
            <div class="class-meta">{meta_note}</div>
        </div>
        {img_block}
    </div>
    """


def render_drug_info_html(record: Optional[Dict[str, Any]]) -> str:
    if not record:
        return """
        <div class="info-card">
            <h3>藥物基本資料</h3>
            <p>在上方輸入英文藥名（例如 <b>Furosemide</b>、<b>Omeprazole</b>、<b>Losartan</b>）或直接點快速範例，就能馬上看到官方結構圖與拆解結果。</p>
        </div>
        """

    drug_name = html.escape(str(record.get("drug_name") or ""))
    cid = record.get("cid")
    pubchem_url = html.escape(str(record.get("pubchem_url") or (f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid else "")))
    formula = html.escape(str(record.get("molecular_formula") or "-"))
    weight = html.escape(str(record.get("molecular_weight") or "-"))
    smiles = html.escape(str(record.get("smiles") or "-"))
    highlighted_iupac = _highlight_iupac_html(
        str(record.get("iupac_name") or ""),
        record.get("substructures") or [],
    )
    cid_link = (
        f'<a class="ext-link" href="{pubchem_url}" target="_blank">前往 PubChem 查看 ↗</a>'
        if cid
        else ""
    )

    return f"""
    <div class="info-card">
        <h3>{drug_name} &nbsp;<span style="font-size:0.84rem;font-weight:500;">{cid_link}</span></h3>
        <div style="font-size:0.92rem;">
            <b>分子式：</b>{formula} &nbsp;｜&nbsp; <b>分子量：</b>{weight} g/mol
        </div>
        <div style="margin-top:10px;font-size:0.9rem;">
            <b>完整化學名稱</b>（黃底為已拆解出的小結構）：
        </div>
        <div class="iupac-box">{highlighted_iupac}</div>
        <details style="margin-top:8px;font-size:0.82rem;">
            <summary style="cursor:pointer;">展開 SMILES 結構碼</summary>
            <div class="iupac-box" style="font-size:0.78rem;">{smiles}</div>
        </details>
    </div>
    """


def render_substructures_html(substructures: List[Dict[str, Any]]) -> str:
    if not substructures:
        return """
        <div class="info-card" style="text-align:center;padding:28px;">
            查詢藥物後，每個拆解出來的小結構都會附上對照圖片顯示在這裡；您也可以在下方手動加入其他結構。
        </div>
        """

    cards: List[str] = []
    for idx, sub in enumerate(substructures, start=1):
        name = html.escape(str(sub.get("name") or ""))
        zh = html.escape(str(sub.get("zh_name") or ""))
        source = str(sub.get("source") or "")
        frag = html.escape(str(sub.get("matched_fragment") or ""))
        cid = sub.get("cid")
        url = html.escape(str(sub.get("pubchem_url") or (f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid else "")))
        letter_link = html.escape(str(sub.get("letter_link") or ""))
        note = html.escape(str(sub.get("note") or ""))
        verified = bool(sub.get("verified", True))

        custom_uri = str(sub.get("custom_image_data") or "").strip()
        has_custom_img = custom_uri.startswith("data:image/")

        if has_custom_img:
            badge_cls = "badge-manual"
            badge_txt = "手動自訂圖片"
        elif "手動文字" in source:
            badge_cls = "badge-manual"
            badge_txt = "手動加入（純文字）"
        elif not verified:
            badge_cls = "badge-warn"
            badge_txt = "查無官方圖"
        elif "手動" in source:
            badge_cls = "badge-manual"
            badge_txt = "手動加入"
        elif "LLM" in source:
            badge_cls = "badge-llm"
            badge_txt = "AI 補充確認"
        else:
            badge_cls = "badge-dict"
            badge_txt = "官方結構確認"

        data_uri = custom_uri if has_custom_img else _img_to_data_uri(str(sub.get("image_path") or ""))
        if data_uri:
            img_html = f'<img class="zoomable-img" src="{data_uri}" alt="{name}（{zh}）" />'
        else:
            img_html = '<span style="color:#94a3b8 !important;font-size:0.84rem;">（純文字項目，無附圖）</span>'

        frag_html = f'<span class="badge badge-frag">名稱片段：{frag}</span>' if frag else ""
        cid_html = (
            f'<a class="ext-link" href="{url}" target="_blank" style="font-size:0.78rem;">原圖 ↗</a>'
            if cid
            else ""
        )
        link_html = f'<div class="sub-link-box"><b>字母聯想：</b>{letter_link}</div>' if letter_link else ""
        note_html = f'<div class="sub-note"><b>藥化筆記：</b>{note}</div>' if note else ""

        cards.append(
            f"""
            <div class="sub-card">
                <div class="sub-img-wrap">{img_html}</div>
                <div>
                    <div class="sub-title">{idx}. {name}</div>
                    <div class="sub-zh">{zh} &nbsp; {cid_html}</div>
                </div>
                <div>
                    <span class="badge {badge_cls}">{badge_txt}</span>
                    {frag_html}
                </div>
                {link_html}
                {note_html}
            </div>
            """
        )

    return f'<div class="sub-grid">{"".join(cards)}</div>'


def render_status_html(message: str, kind: str = "live") -> str:
    cls_map = {
        "memory": "status-memory",
        "live": "status-live",
        "warn": "status-warn",
        "err": "status-err",
    }
    cls = cls_map.get(kind, "status-live")
    return f'<div class="status-pill {cls}">{message}</div>'


def _substructure_choices(substructures: List[Dict[str, Any]]) -> List[str]:
    choices = []
    for idx, s in enumerate(substructures, start=1):
        zh = f" ({s.get('zh_name')})" if s.get("zh_name") else ""
        choices.append(f"{idx}. {s.get('name', '')}{zh}")
    return choices


def _note_image_choices(note_images: List[Dict[str, Any]]) -> List[str]:
    choices = []
    for idx, item in enumerate(note_images or [], start=1):
        cap = str(item.get("caption") or "").strip()
        label = cap[:24] if cap else f"未命名附圖 {idx}"
        choices.append(f"{idx}. {label}")
    return choices


def render_note_images_html(note_images: List[Dict[str, Any]], empty_hint: bool = False) -> str:
    valid_items = [
        item
        for item in (note_images or [])
        if isinstance(item, dict) and str(item.get("data_uri") or "").startswith("data:image/")
    ]
    if not valid_items:
        if empty_hint:
            return '<div class="note-img-empty">目前還沒有附加筆記圖片。可以在下方上傳課本截圖、老師 PPT 或手繪筆記（可放多張，會自動壓縮保存）。</div>'
        return ""

    cards: List[str] = []
    for idx, item in enumerate(valid_items, start=1):
        uri = html.escape(str(item["data_uri"]))
        cap = html.escape(str(item.get("caption") or "").strip() or f"筆記附圖 {idx}")
        cards.append(
            f"""
            <div class="note-img-card">
                <img class="zoomable-img" src="{uri}" alt="圖 {idx}：{cap}" />
                <div class="note-img-caption">
                    <span><b>圖 {idx}：</b>{cap}</span>
                    <span class="zoom-hint">🔍 點擊圖片可全螢幕放大</span>
                </div>
            </div>
            """
        )

    header = '<div class="note-img-section-title">🖼️ 筆記附圖（點擊圖片可全螢幕放大檢視）</div>' if not empty_hint else ""
    grid_cls = "note-img-grid compact" if empty_hint else "note-img-grid"
    return f'{header}<div class="{grid_cls}">{"".join(cards)}</div>'


def _render_preview_markdown(
    drug_class: str,
    class_text: str,
    letter_analysis: str,
    mnemonic: str,
    sar_notes: str,
) -> str:
    sections = []
    if (drug_class and drug_class.strip()) or (class_text and class_text.strip()):
        cls_block = "## 🏷️ 藥物類型與共通結構\n"
        if drug_class and drug_class.strip():
            cls_block += f"- **藥物類型**：{drug_class.strip()}\n"
        if class_text and class_text.strip():
            cls_block += f"- **共通結構**：{class_text.strip()}"
        sections.append(cls_block)
    if mnemonic and mnemonic.strip():
        sections.append(f"## 🎯 記憶口訣\n> {mnemonic.strip().replace(chr(10), chr(10) + '> ')}")
    if letter_analysis and letter_analysis.strip():
        sections.append(f"## 🔤 字根與字母拆解\n{letter_analysis.strip()}")
    if sar_notes and sar_notes.strip():
        sections.append(f"## 🧬 藥化重點與個人筆記\n{sar_notes.strip()}")
    if not sections:
        return "（查詢藥物後，這裡會顯示完整筆記內容）"
    return "\n\n---\n\n".join(sections)


def _format_memory_table(
    store: Any,
    search_text: str = "",
    only_corrected: bool = False,
) -> Tuple[List[List[Any]], List[str], str]:
    rows = browser_store.list_drugs(store, search_text=search_text, only_corrected=only_corrected)
    table_data: List[List[Any]] = []
    drug_names: List[str] = []

    for r in rows:
        name = str(r.get("drug_name") or "")
        drug_names.append(name)
        subs = r.get("substructures") or []
        sub_preview = "、".join(str(s.get("zh_name") or s.get("name") or "") for s in subs[:4])
        if len(subs) > 4:
            sub_preview += f" 等 {len(subs)} 項"
        mnemonic_short = str(r.get("mnemonic") or "").replace("\n", " ")[:44]
        status_label = "已整理" if r.get("is_user_corrected") else "系統暫存"
        table_data.append(
            [
                name,
                str(r.get("drug_class") or "-"),
                len(subs),
                sub_preview,
                status_label,
                mnemonic_short,
                str(r.get("updated_at") or ""),
            ]
        )

    stats = browser_store.get_stats(store)
    stats_md = (
        f"📒 **我的個人筆記本**：這台電腦目前已存 **{stats['total']}** 個藥物（已使用空間約 **{stats['size_kb']} KB / {stats['quota_kb']} KB**）。\n\n"
        f"🔒 所有筆記只儲存在**您這台電腦目前的瀏覽器**中，與其他人完全獨立互不影響；換電腦前可用下方「匯出筆記檔」備份帶著走。"
    )
    return table_data, drug_names, stats_md


def _pack_record_outputs(record: Optional[Dict[str, Any]], status_markup: str):
    if not record:
        return (
            None,
            status_markup,
            render_class_card_html(None),
            "",
            "",
            "",
            None,
            None,
            render_drug_info_html(None),
            render_substructures_html([]),
            gr.update(choices=[], value=None),
            "",
            "",
            "",
            "",
            "",
            render_note_images_html([], empty_hint=False),
            render_note_images_html([], empty_hint=True),
            gr.update(choices=[], value=None),
            None,
        )

    subs = record.get("substructures") or []
    choices = _substructure_choices(subs)
    note_images = record.get("note_images") or []
    note_img_choices = _note_image_choices(note_images)
    drug_class = str(record.get("drug_class") or "")
    class_text = str(record.get("class_common_structure_text") or "")
    class_query = str(record.get("class_common_structure_query") or "")
    letter_analysis = str(record.get("letter_analysis") or "")
    mnemonic = str(record.get("mnemonic") or "")
    sar_notes = str(record.get("sar_notes") or "")
    correction_notes = str(record.get("correction_notes") or "")

    return (
        record,
        status_markup,
        render_class_card_html(record),
        drug_class,
        class_text,
        class_query,
        None,
        record.get("main_image_path") or None,
        render_drug_info_html(record),
        render_substructures_html(subs),
        gr.update(choices=choices, value=choices[0] if choices else None),
        _render_preview_markdown(drug_class, class_text, letter_analysis, mnemonic, sar_notes),
        letter_analysis,
        mnemonic,
        sar_notes,
        correction_notes,
        render_note_images_html(note_images, empty_hint=False),
        render_note_images_html(note_images, empty_hint=True),
        gr.update(choices=note_img_choices, value=note_img_choices[0] if note_img_choices else None),
        None,
    )


# ==================== 核心互動事件處理 ====================

def run_analyze(
    user_store: Any,
    drug_query: str,
    api_key: str,
    model_name: str,
    force_regenerate: bool,
):
    query = (drug_query or "").strip()
    if not query:
        return _pack_record_outputs(
            None,
            render_status_html("請先輸入英文藥名（例如 <b>Furosemide</b>、<b>Omeprazole</b>），或直接點擊下方的快速範例。", "warn"),
        )

    # 1. 先從「這台電腦瀏覽器自己的筆記本」尋找
    if not force_regenerate:
        cached = browser_store.get_drug(user_store, query)
        if cached:
            cached = ensure_local_images_exist(cached)
            status_msg = (
                f"📒 <b>已開啟您的個人筆記：「{html.escape(cached['drug_name'])}」</b>（最後更新：{cached.get('updated_at')}）。"
                f"<br/>您可以繼續修改內容，或按「🔄 重新用 AI 產生」重新整理一次。"
            )
            return _pack_record_outputs(cached, render_status_html(status_msg, "memory"))

    # 2. 向官方資料庫查結構圖
    try:
        drug = fetch_drug_info(query)
    except Exception as exc:
        return _pack_record_outputs(
            None,
            render_status_html(f"找不到這個藥物：{html.escape(str(exc))}", "err"),
        )

    if not force_regenerate:
        cached_by_cid = browser_store.get_drug_by_cid(user_store, drug.cid)
        if cached_by_cid:
            cached_by_cid = ensure_local_images_exist(cached_by_cid)
            status_msg = (
                f"📒 <b>已找到您存過的筆記：「{html.escape(cached_by_cid['drug_name'])}」</b>（最後更新：{cached_by_cid.get('updated_at')}）。"
            )
            return _pack_record_outputs(cached_by_cid, render_status_html(status_msg, "memory"))

    # 3. 拆解結構並抓對照圖
    dict_subs = extract_verified_substructures_from_iupac(drug.iupac_name)

    # 4. 僅參考「這位使用者自己存過的筆記風格」（彼此完全獨立）
    few_shot_examples = browser_store.get_few_shot_examples(
        user_store,
        target_drug_name=drug.drug_name,
        target_substructure_names=[s.name for s in dict_subs],
        limit=3,
    )

    # 5. 文字分析與口訣生成
    llm_res = analyze_drug_with_gemini(
        drug=drug,
        dict_substructures=dict_subs,
        few_shot_examples=few_shot_examples,
        api_key=api_key,
        model_name=model_name,
    )

    subs_dicts = [s.to_dict() for s in llm_res.substructures]
    record: Dict[str, Any] = {
        "drug_key": drug.drug_name.lower(),
        "drug_name": drug.drug_name,
        "cid": drug.cid,
        "iupac_name": drug.iupac_name,
        "molecular_formula": drug.molecular_formula,
        "molecular_weight": drug.molecular_weight,
        "smiles": drug.smiles,
        "pubchem_url": drug.pubchem_url,
        "main_image_path": drug.main_image_path,
        "substructures": subs_dicts,
        "drug_class": llm_res.drug_class,
        "class_common_structure_text": llm_res.class_common_structure_text,
        "class_common_structure_query": llm_res.class_common_structure_query,
        "class_common_structure_cid": llm_res.class_common_structure_cid,
        "class_common_structure_url": llm_res.class_common_structure_url,
        "class_common_structure_image_path": llm_res.class_common_structure_image_path,
        "class_common_structure_image_data": "",
        "class_common_structure_source": llm_res.class_common_structure_source,
        "letter_analysis": llm_res.letter_analysis,
        "mnemonic": llm_res.mnemonic,
        "sar_notes": llm_res.sar_notes,
        "note_images": [],
        "is_user_corrected": False,
        "correction_notes": "",
    }

    notes_html: List[str] = []
    if llm_res.used_llm:
        notes_html.append(
            f"✨ <b>查詢完成！</b>已為「{html.escape(drug.drug_name)}」整理好結構圖、<b>{len(subs_dicts)}</b> 個拆解小結構與記憶口訣。"
        )
        status_kind = "live"
    else:
        notes_html.append(f"{html.escape(llm_res.warning)}")
        status_kind = "warn"

    if llm_res.few_shot_used:
        joined = "、".join(html.escape(n) for n in llm_res.few_shot_used)
        notes_html.append(f"💡 本次也參考了您之前存過的筆記風格（{joined}）。")

    if llm_res.rejected_substructures:
        rej_str = "、".join(html.escape(r["name"]) for r in llm_res.rejected_substructures)
        notes_html.append(f"🛡️ 已自動略過 {len(llm_res.rejected_substructures)} 個找不到官方對應結構圖的項目（{rej_str}）。")

    notes_html.append("想要修改任何文字、自己放圖片或增減小結構，改完後按最下方的「💾 儲存我的筆記」即可保存在您的瀏覽器中。")
    return _pack_record_outputs(record, render_status_html("<br/>".join(notes_html), status_kind))


# ==================== 藥物類型與共通結構編輯事件 ====================

def handle_update_class_text_preview(
    current_record: Optional[Dict[str, Any]],
    drug_class: str,
    class_text: str,
):
    if not current_record:
        return current_record, render_class_card_html(None)
    updated = dict(current_record)
    updated["drug_class"] = drug_class or ""
    updated["class_common_structure_text"] = class_text or ""
    return updated, render_class_card_html(updated)


def handle_fetch_class_pubchem_image(
    current_record: Optional[Dict[str, Any]],
    drug_class: str,
    class_text: str,
    class_query: str,
):
    if not current_record:
        return (
            current_record,
            render_status_html("請先查詢一個藥物，再設定共通結構圖。", "warn"),
            render_class_card_html(None),
        )

    q = (class_query or "").strip()
    updated = dict(current_record)
    updated["drug_class"] = drug_class or ""
    updated["class_common_structure_text"] = class_text or ""
    updated["class_common_structure_query"] = q

    if not q:
        updated["class_common_structure_cid"] = None
        updated["class_common_structure_url"] = ""
        updated["class_common_structure_image_path"] = ""
        updated["class_common_structure_image_data"] = ""
        updated["class_common_structure_source"] = "none"
        return (
            updated,
            render_status_html("已切換為純文字顯示（不放圖）。", "live"),
            render_class_card_html(updated),
        )

    try:
        res = fetch_class_scaffold_from_pubchem(q)
    except Exception as exc:
        return (
            updated,
            render_status_html(f"搜尋共通結構圖時發生錯誤：{html.escape(str(exc))}", "err"),
            render_class_card_html(updated),
        )

    if not res["found"]:
        updated["class_common_structure_cid"] = None
        updated["class_common_structure_url"] = ""
        updated["class_common_structure_image_path"] = ""
        updated["class_common_structure_image_data"] = ""
        updated["class_common_structure_source"] = "none"
        return (
            updated,
            render_status_html(
                f"在官方資料庫找不到「<b>{html.escape(q)}</b>」，因此不顯示圖片（僅保留文字）。您可以換個英文結構名稱試試，或在右側直接上傳自己的圖片。",
                "warn",
            ),
            render_class_card_html(updated),
        )

    updated["class_common_structure_cid"] = res["cid"]
    updated["class_common_structure_url"] = res["pubchem_url"]
    updated["class_common_structure_image_path"] = res["image_path"]
    updated["class_common_structure_image_data"] = ""
    updated["class_common_structure_source"] = "pubchem"
    return (
        updated,
        render_status_html(
            f"✅ 已找到「<b>{html.escape(q)}</b>」的官方結構圖！記得按最下方的「💾 儲存我的筆記」永久保存。",
            "memory",
        ),
        render_class_card_html(updated),
    )


def handle_apply_custom_class_image(
    current_record: Optional[Dict[str, Any]],
    drug_class: str,
    class_text: str,
    uploaded_img_path: Optional[str],
):
    if not current_record:
        return (
            current_record,
            render_status_html("請先查詢一個藥物，再上傳圖片。", "warn"),
            render_class_card_html(None),
        )
    if not uploaded_img_path or not os.path.exists(uploaded_img_path):
        return (
            current_record,
            render_status_html("請先在右側框框選擇或拖曳一張圖片。", "warn"),
            render_class_card_html(current_record),
        )

    try:
        data_uri, size_kb = browser_store.compress_image_to_data_uri(uploaded_img_path, max_side=900, quality=82)
    except Exception as exc:
        return (
            current_record,
            render_status_html(f"圖片讀取失敗，請換一張常見圖片格式（PNG/JPG）：{html.escape(str(exc))}", "err"),
            render_class_card_html(current_record),
        )

    updated = dict(current_record)
    updated["drug_class"] = drug_class or ""
    updated["class_common_structure_text"] = class_text or ""
    updated["class_common_structure_cid"] = None
    updated["class_common_structure_url"] = ""
    updated["class_common_structure_image_path"] = ""
    updated["class_common_structure_image_data"] = data_uri
    updated["class_common_structure_source"] = "user_upload"

    return (
        updated,
        render_status_html(
            f"🖼️ <b>已放上您的圖片</b>（已自動最佳化為 {size_kb} KB，節省瀏覽器空間）！按最下方的「💾 儲存我的筆記」就會永久記住這張圖。",
            "memory",
        ),
        render_class_card_html(updated),
    )


def handle_clear_class_image(
    current_record: Optional[Dict[str, Any]],
    drug_class: str,
    class_text: str,
):
    if not current_record:
        return (
            current_record,
            render_status_html("目前還沒有查詢藥物。", "warn"),
            render_class_card_html(None),
            None,
        )
    updated = dict(current_record)
    updated["drug_class"] = drug_class or ""
    updated["class_common_structure_text"] = class_text or ""
    updated["class_common_structure_cid"] = None
    updated["class_common_structure_url"] = ""
    updated["class_common_structure_image_path"] = ""
    updated["class_common_structure_image_data"] = ""
    updated["class_common_structure_source"] = "none"
    return (
        updated,
        render_status_html("已移除共通結構圖，改為純文字顯示。按「💾 儲存我的筆記」即可永久生效。", "live"),
        render_class_card_html(updated),
        None,
    )


# ==================== 手動增刪子結構與存檔 ====================

def handle_add_substructure(
    current_record: Optional[Dict[str, Any]],
    new_sub_name: str,
    new_sub_zh: str,
    new_sub_link: str,
    uploaded_img_path: Optional[str],
    allow_text_only: bool,
):
    if not current_record:
        return (
            current_record,
            render_status_html("請先查詢一個藥物，再新增小結構。", "warn"),
            render_drug_info_html(None),
            render_substructures_html([]),
            gr.update(choices=[], value=None),
            new_sub_name,
            new_sub_zh,
            new_sub_link,
            None,
        )

    sub_q = (new_sub_name or "").strip()
    zh_clean = (new_sub_zh or "").strip()
    link_clean = (new_sub_link or "").strip()

    if not sub_q and not zh_clean:
        subs = current_record.get("substructures") or []
        return (
            current_record,
            render_status_html("請輸入要加入的結構名稱（英文或中文皆可；沒上傳圖片時請填英文名以查詢官方圖）。", "warn"),
            render_drug_info_html(current_record),
            render_substructures_html(subs),
            gr.update(),
            new_sub_name,
            new_sub_zh,
            new_sub_link,
            uploaded_img_path,
        )

    # 情況一：使用者自己上傳了圖片 → 不受 PubChem 限制，直接壓縮加入！
    if uploaded_img_path and os.path.exists(uploaded_img_path):
        try:
            data_uri, size_kb = browser_store.compress_image_to_data_uri(uploaded_img_path, max_side=600, quality=80)
        except Exception as exc:
            subs = current_record.get("substructures") or []
            return (
                current_record,
                render_status_html(f"圖片讀取失敗，請換一張常見圖片格式（PNG/JPG）：{html.escape(str(exc))}", "err"),
                render_drug_info_html(current_record),
                render_substructures_html(subs),
                gr.update(),
                new_sub_name,
                new_sub_zh,
                new_sub_link,
                uploaded_img_path,
            )

        display_en = sub_q or zh_clean
        matched_frag = sub_q if (sub_q and sub_q.lower() in str(current_record.get("iupac_name") or "").lower()) else ""
        custom_sub = {
            "name": display_en,
            "zh_name": zh_clean if sub_q else "",
            "category": "自訂小結構",
            "cid": None,
            "matched_fragment": matched_frag,
            "source": "使用者手動自訂圖",
            "verified": True,
            "image_path": "",
            "custom_image_data": data_uri,
            "pubchem_url": "",
            "note": "",
            "letter_link": link_clean,
        }
        updated = dict(current_record)
        subs = list(updated.get("substructures") or [])
        subs.append(custom_sub)
        updated["substructures"] = subs
        choices = _substructure_choices(subs)

        return (
            updated,
            render_status_html(
                f"🖼️ 已用您自己上傳的圖片加入「<b>{html.escape(display_en)}</b>」（已壓縮為 {size_kb} KB）！記得按最下方的「💾 儲存我的筆記」永久保存。",
                "memory",
            ),
            render_drug_info_html(updated),
            render_substructures_html(subs),
            gr.update(choices=choices, value=choices[-1]),
            "",
            "",
            "",
            None,
        )

    # 情況二：沒有上傳圖片 → 嘗試向 PubChem 查官方結構圖
    if not sub_q:
        subs = current_record.get("substructures") or []
        return (
            current_record,
            render_status_html("沒上傳圖片時，請輸入英文結構名以查詢官方圖；或者直接上傳自己的圖片／勾選純文字加入。", "warn"),
            render_drug_info_html(current_record),
            render_substructures_html(subs),
            gr.update(),
            new_sub_name,
            new_sub_zh,
            new_sub_link,
            None,
        )

    try:
        item = fetch_substructure_item(
            name=sub_q,
            matched_fragment=sub_q if sub_q.lower() in str(current_record.get("iupac_name") or "").lower() else "",
            source="使用者手動新增",
            zh_name=zh_clean,
            letter_link=link_clean,
        )
    except Exception as exc:
        subs = current_record.get("substructures") or []
        return (
            current_record,
            render_status_html(f"查詢「{html.escape(sub_q)}」時發生錯誤：{html.escape(str(exc))}", "err"),
            render_drug_info_html(current_record),
            render_substructures_html(subs),
            gr.update(),
            new_sub_name,
            new_sub_zh,
            new_sub_link,
            None,
        )

    if not item.verified:
        if allow_text_only:
            updated = dict(current_record)
            subs = list(updated.get("substructures") or [])
            subs.append(
                {
                    "name": sub_q,
                    "zh_name": zh_clean,
                    "category": "自訂小結構",
                    "cid": None,
                    "matched_fragment": sub_q if sub_q.lower() in str(current_record.get("iupac_name") or "").lower() else "",
                    "source": "使用者手動文字",
                    "verified": True,
                    "image_path": "",
                    "custom_image_data": "",
                    "pubchem_url": "",
                    "note": "",
                    "letter_link": link_clean,
                }
            )
            updated["substructures"] = subs
            choices = _substructure_choices(subs)
            return (
                updated,
                render_status_html(
                    f"✅ 在 PubChem 查無官方圖，已依您的勾選改以純文字加入「<b>{html.escape(sub_q)}</b>」！記得按「💾 儲存我的筆記」保存。",
                    "memory",
                ),
                render_drug_info_html(updated),
                render_substructures_html(subs),
                gr.update(choices=choices, value=choices[-1]),
                "",
                "",
                "",
                None,
            )

        subs = current_record.get("substructures") or []
        return (
            current_record,
            render_status_html(
                f"在 PubChem 找不到「<b>{html.escape(sub_q)}</b>」的官方結構圖！您可以<b>直接在下方上傳自己的圖片</b>再按一次加入，或是勾選「查無官方圖時也允許純文字加入」。",
                "warn",
            ),
            render_drug_info_html(current_record),
            render_substructures_html(subs),
            gr.update(),
            new_sub_name,
            new_sub_zh,
            new_sub_link,
            None,
        )

    updated = dict(current_record)
    subs = list(updated.get("substructures") or [])
    if any(s.get("cid") == item.cid for s in subs if item.cid is not None):
        return (
            updated,
            render_status_html(f"「{html.escape(item.name)}」已經在清單中囉！", "live"),
            render_drug_info_html(updated),
            render_substructures_html(subs),
            gr.update(),
            "",
            "",
            "",
            None,
        )

    subs.append(item.to_dict())
    updated["substructures"] = subs
    choices = _substructure_choices(subs)

    return (
        updated,
        render_status_html(
            f"✅ 已加入「<b>{html.escape(item.name)}</b>」與對應官方結構圖！記得按最下方的「💾 儲存我的筆記」永久保存。",
            "memory",
        ),
        render_drug_info_html(updated),
        render_substructures_html(subs),
        gr.update(choices=choices, value=choices[-1]),
        "",
        "",
        "",
        None,
    )


def handle_remove_substructure(current_record: Optional[Dict[str, Any]], selected_choice: Optional[str]):
    if not current_record or not selected_choice:
        return (
            current_record,
            render_status_html("請先選擇要移除的小結構。", "warn"),
            render_drug_info_html(current_record),
            render_substructures_html((current_record or {}).get("substructures") or []),
            gr.update(),
        )

    updated = dict(current_record)
    subs = list(updated.get("substructures") or [])
    try:
        idx = int(selected_choice.split(".", 1)[0]) - 1
    except Exception:
        idx = -1

    if 0 <= idx < len(subs):
        removed = subs.pop(idx)
        updated["substructures"] = subs
        choices = _substructure_choices(subs)
        return (
            updated,
            render_status_html(
                f"已移除「<b>{html.escape(str(removed.get('name', '')))}</b>」。按「💾 儲存我的筆記」即可永久保存。",
                "live",
            ),
            render_drug_info_html(updated),
            render_substructures_html(subs),
            gr.update(choices=choices, value=choices[0] if choices else None),
        )

    return (
        current_record,
        render_status_html("找不到這個小結構項目。", "warn"),
        render_drug_info_html(current_record),
        render_substructures_html(subs),
        gr.update(),
    )


def handle_add_note_image(
    current_record: Optional[Dict[str, Any]],
    uploaded_img_path: Optional[str],
    caption: str,
):
    if not current_record:
        return (
            current_record,
            render_status_html("請先查詢一個藥物，再把圖片加入筆記。", "warn"),
            render_note_images_html([], empty_hint=False),
            render_note_images_html([], empty_hint=True),
            gr.update(choices=[], value=None),
            None,
            caption,
        )

    existing_imgs = list(current_record.get("note_images") or [])
    if not uploaded_img_path or not os.path.exists(uploaded_img_path):
        return (
            current_record,
            render_status_html("請先選擇或拖曳一張圖片到上傳框中。", "warn"),
            render_note_images_html(existing_imgs, empty_hint=False),
            render_note_images_html(existing_imgs, empty_hint=True),
            gr.update(),
            uploaded_img_path,
            caption,
        )

    try:
        # 筆記附圖提高至 1400px（畫質 82%），講義或手寫小字放大後依然清晰
        data_uri, size_kb = browser_store.compress_image_to_data_uri(uploaded_img_path, max_side=1400, quality=82)
    except Exception as exc:
        return (
            current_record,
            render_status_html(f"圖片讀取失敗，請換一張常見圖片格式（PNG/JPG）：{html.escape(str(exc))}", "err"),
            render_note_images_html(existing_imgs, empty_hint=False),
            render_note_images_html(existing_imgs, empty_hint=True),
            gr.update(),
            uploaded_img_path,
            caption,
        )

    updated = dict(current_record)
    existing_imgs.append({"caption": (caption or "").strip(), "data_uri": data_uri})
    updated["note_images"] = existing_imgs
    choices = _note_image_choices(existing_imgs)

    return (
        updated,
        render_status_html(
            f"🖼️ <b>已加入第 {len(existing_imgs)} 張筆記附圖</b>（已自動最佳化為 {size_kb} KB）！改完記得按最下方的「💾 儲存我的筆記」永久保存。",
            "memory",
        ),
        render_note_images_html(existing_imgs, empty_hint=False),
        render_note_images_html(existing_imgs, empty_hint=True),
        gr.update(choices=choices, value=choices[-1]),
        None,
        "",
    )


def handle_remove_note_image(
    current_record: Optional[Dict[str, Any]],
    selected_choice: Optional[str],
):
    if not current_record or not selected_choice:
        imgs = list((current_record or {}).get("note_images") or [])
        return (
            current_record,
            render_status_html("請先選擇要移除的筆記附圖。", "warn"),
            render_note_images_html(imgs, empty_hint=False),
            render_note_images_html(imgs, empty_hint=True),
            gr.update(),
        )

    updated = dict(current_record)
    imgs = list(updated.get("note_images") or [])
    try:
        idx = int(selected_choice.split(".", 1)[0]) - 1
    except Exception:
        idx = -1

    if 0 <= idx < len(imgs):
        imgs.pop(idx)
        updated["note_images"] = imgs
        choices = _note_image_choices(imgs)
        return (
            updated,
            render_status_html("已移除這張筆記附圖。記得按「💾 儲存我的筆記」才會永久生效。", "live"),
            render_note_images_html(imgs, empty_hint=False),
            render_note_images_html(imgs, empty_hint=True),
            gr.update(choices=choices, value=choices[0] if choices else None),
        )

    return (
        current_record,
        render_status_html("找不到這張筆記附圖。", "warn"),
        render_note_images_html(imgs, empty_hint=False),
        render_note_images_html(imgs, empty_hint=True),
        gr.update(),
    )


def handle_save_correction(
    user_store: Any,
    current_record: Optional[Dict[str, Any]],
    drug_class: str,
    class_text: str,
    class_query: str,
    letter_analysis: str,
    mnemonic: str,
    sar_notes: str,
    correction_notes: str,
    mem_search: str,
    mem_only_corrected: bool,
):
    store = browser_store.ensure_store(user_store)
    if not current_record:
        table_data, drug_names, stats_md = _format_memory_table(store, mem_search, mem_only_corrected)
        return (
            store,
            current_record,
            render_status_html("目前沒有可儲存的藥物，請先查詢一個藥物。", "warn"),
            render_class_card_html(None),
            "",
            table_data,
            gr.update(choices=drug_names),
            stats_md,
        )

    updated = dict(current_record)
    updated["drug_class"] = drug_class or ""
    updated["class_common_structure_text"] = class_text or ""
    updated["class_common_structure_query"] = class_query or ""
    updated["letter_analysis"] = letter_analysis or ""
    updated["mnemonic"] = mnemonic or ""
    updated["sar_notes"] = sar_notes or ""
    updated["correction_notes"] = correction_notes or ""

    try:
        new_store, saved = browser_store.save_drug(store, updated, is_user_corrected=True)
    except ValueError as exc:
        table_data, drug_names, stats_md = _format_memory_table(store, mem_search, mem_only_corrected)
        return (
            store,
            updated,
            render_status_html(f"⚠️ {html.escape(str(exc))}", "warn"),
            render_class_card_html(updated),
            _render_preview_markdown(drug_class, class_text, letter_analysis, mnemonic, sar_notes),
            table_data,
            gr.update(choices=drug_names),
            stats_md,
        )

    # 畫面上的 current_record 保留本地快取圖路徑以便繼續預覽
    hydrated = ensure_local_images_exist(dict(saved))
    table_data, drug_names, stats_md = _format_memory_table(new_store, mem_search, mem_only_corrected)
    preview_md = _render_preview_markdown(
        hydrated.get("drug_class", ""),
        hydrated.get("class_common_structure_text", ""),
        hydrated["letter_analysis"],
        hydrated["mnemonic"],
        hydrated["sar_notes"],
    )

    msg = (
        f"💾 <b>已儲存「{html.escape(hydrated['drug_name'])}」到這台電腦的個人筆記本！</b>（更新時間：{hydrated['updated_at']}）<br/>"
        f"這份筆記只存在您的瀏覽器裡，不會影響別人；下次查這顆藥會直接打開您修改好的版本。"
    )
    return (
        new_store,
        hydrated,
        render_status_html(msg, "memory"),
        render_class_card_html(hydrated),
        preview_md,
        table_data,
        gr.update(choices=drug_names, value=hydrated["drug_name"]),
        stats_md,
    )


def handle_refresh_memory(user_store: Any, search_text: str, only_corrected: bool):
    table_data, drug_names, stats_md = _format_memory_table(user_store, search_text, only_corrected)
    return table_data, gr.update(choices=drug_names, value=drug_names[0] if drug_names else None), stats_md


def handle_load_from_memory(user_store: Any, selected_drug: Optional[str]):
    if not selected_drug:
        return (gr.update(), gr.update()) + (
            gr.update(),
            render_status_html("請先選擇一筆藥物筆記。", "warn"),
        ) + (gr.update(),) * 18

    rec = browser_store.get_drug(user_store, selected_drug)
    if not rec:
        return (gr.update(), gr.update()) + (
            gr.update(),
            render_status_html(f"筆記本找不到「{html.escape(selected_drug)}」。", "err"),
        ) + (gr.update(),) * 18

    rec = ensure_local_images_exist(rec)
    status_msg = f"📒 已打開您的個人筆記：「<b>{html.escape(rec['drug_name'])}</b>」（最後更新：{rec.get('updated_at')}）。"
    return (gr.Tabs(selected=0), rec["drug_name"]) + _pack_record_outputs(rec, render_status_html(status_msg, "memory"))


def handle_delete_from_memory(user_store: Any, selected_drug: Optional[str], search_text: str, only_corrected: bool):
    store = browser_store.ensure_store(user_store)
    if not selected_drug:
        table_data, drug_names, stats_md = _format_memory_table(store, search_text, only_corrected)
        return store, "請先選擇要刪除的藥物。", table_data, gr.update(choices=drug_names), stats_md

    new_store, ok = browser_store.delete_drug(store, selected_drug)
    table_data, drug_names, stats_md = _format_memory_table(new_store, search_text, only_corrected)
    msg = f"🗑️ 已刪除「{selected_drug}」的筆記。" if ok else f"找不到「{selected_drug}」。"
    return new_store, msg, table_data, gr.update(choices=drug_names, value=drug_names[0] if drug_names else None), stats_md


def handle_export_json(user_store: Any):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = EXPORT_DIR / f"my_drug_notes_{ts}.json"
    saved_path = browser_store.export_store_to_json_file(user_store, out_path)
    return str(saved_path), f"📤 已匯出您的個人筆記檔：`{saved_path.name}`（點上方即可下載備份，或傳給同學／換電腦匯入）。"


def handle_import_json(user_store: Any, file_obj, search_text: str, only_corrected: bool):
    store = browser_store.ensure_store(user_store)
    if not file_obj:
        table_data, drug_names, stats_md = _format_memory_table(store, search_text, only_corrected)
        return store, "請先選擇要匯入的筆記檔（.json）。", table_data, gr.update(choices=drug_names), stats_md

    file_path = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", str(file_obj))
    try:
        new_store, imported, skipped = browser_store.import_json_file_into_store(store, Path(file_path))
        table_data, drug_names, stats_md = _format_memory_table(new_store, search_text, only_corrected)
        return (
            new_store,
            f"📥 匯入完成！已將 **{imported}** 筆藥物筆記存入這台電腦的瀏覽器（略過 {skipped} 筆）。",
            table_data,
            gr.update(choices=drug_names, value=drug_names[0] if drug_names else None),
            stats_md,
        )
    except Exception as exc:
        table_data, drug_names, stats_md = _format_memory_table(store, search_text, only_corrected)
        return store, f"匯入失敗：{exc}", table_data, gr.update(choices=drug_names), stats_md


# ==================== Tab 3: 常見結構小字典 ====================

def _filter_dict_rows(category_filter: str, keyword: str) -> Tuple[List[List[str]], List[str]]:
    kw = (keyword or "").strip().lower()
    rows: List[List[str]] = []
    choices: List[str] = []

    for spec in MEDCHEM_SUBSTRUCTURES:
        if category_filter and category_filter != "全部" and spec.category != category_filter:
            continue
        blob = f"{spec.display_name} {spec.zh_name} {spec.pubchem_query} {spec.medchem_note}".lower()
        if kw and kw not in blob:
            continue
        rows.append([spec.display_name, spec.zh_name, spec.category, spec.medchem_note])
        choices.append(f"{spec.display_name} ({spec.zh_name})")
    return rows, choices


def handle_filter_dict(category_filter: str, keyword: str):
    rows, choices = _filter_dict_rows(category_filter, keyword)
    return rows, gr.update(choices=choices, value=choices[0] if choices else None)


def handle_preview_dict_item(selected_label: Optional[str]):
    if not selected_label:
        return None, "請先從選單選擇一個結構。"
    name_part = selected_label.split(" (", 1)[0].strip()
    spec = find_spec_by_name(name_part)
    if not spec:
        return None, f"找不到「{selected_label}」。"
    try:
        item = fetch_substructure_item(
            name=spec.pubchem_query,
            source="IUPAC字典+PubChem驗證",
            zh_name=spec.zh_name,
            category=spec.category,
            note=spec.medchem_note,
        )
        md = (
            f"### {spec.display_name}（{spec.zh_name}）\n"
            f"- **分類**：{spec.category}\n"
            f"- **官方結構連結**：[前往 PubChem 查看 ↗]({item.pubchem_url})\n"
            f"- **藥化重點**：{spec.medchem_note}"
        )
        return item.image_path or None, md
    except Exception as exc:
        return None, f"無法取得結構圖：{exc}"


# ==================== 建立 Gradio 介面 ====================

def build_app() -> gr.Blocks:
    dict_categories = ["全部"] + sorted({s.category for s in MEDCHEM_SUBSTRUCTURES})
    init_dict_rows, init_dict_choices = _filter_dict_rows("全部", "")
    has_server_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    api_key_placeholder = (
        "已內建 AI 金鑰，留空即可直接使用（也可貼上自己的金鑰）"
        if has_server_key
        else "貼上免費 Gemini 金鑰（留空也能查結構圖與做筆記）"
    )

    with gr.Blocks(title="結構不靠通靈：藥學生的分子拆解煉金術") as demo:
        # 每位訪客獨立存在自己瀏覽器 localStorage 的個人筆記本
        user_store = gr.BrowserState(
            default_value={},
            storage_key=BROWSER_STORAGE_KEY,
            secret=BROWSER_STATE_SECRET,
        )
        current_record_state = gr.State(value=None)

        gr.HTML(
            """
            <div class="hero-banner">
                <h1>🔬 結構不靠通靈：藥學生的分子拆解煉金術</h1>
                <p>輸入藥名就能查出正確結構圖，自動拆成好記的小結構、標出同類藥共通點並整理字根口訣；還能隨時修改內容、上傳自己的圖片並存進<b>只屬於這台電腦的個人筆記本</b>，每個人各自獨立、完全互不影響！</p>
            </div>
            """
        )

        with gr.Tabs() as main_tabs:
            # ==================== TAB 1 ====================
            with gr.TabItem("🧪 查藥與拆解", id=0):
                with gr.Row():
                    drug_input = gr.Textbox(
                        label="輸入英文藥名",
                        placeholder="例如：Furosemide、Hydrochlorothiazide、Omeprazole、Losartan",
                        scale=3,
                    )
                    api_key_input = gr.Textbox(
                        label="AI 金鑰（選填，填入後會自動寫口訣）",
                        value="",  # 安全原則：絕不把伺服器金鑰送回前端瀏覽器
                        type="password",
                        placeholder=api_key_placeholder,
                        scale=2,
                    )
                    model_select = gr.Dropdown(
                        label="AI 模型",
                        choices=["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"],
                        value=DEFAULT_GEMINI_MODEL if DEFAULT_GEMINI_MODEL in ("gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash") else "gemini-3.5-flash-lite",
                        scale=1,
                    )

                with gr.Row():
                    analyze_btn = gr.Button("🔍 查詢藥物", variant="primary", scale=2)
                    regen_btn = gr.Button("🔄 重新用 AI 產生", variant="secondary", scale=1)

                with gr.Row():
                    gr.Markdown("**快速試用（點一下自動填入藥名）：**")
                with gr.Row():
                    for ex_name in QUICK_EXAMPLES:
                        btn = gr.Button(ex_name, size="sm")
                        btn.click(fn=lambda n=ex_name: n, outputs=drug_input)

                status_html = gr.HTML(
                    value=render_status_html(
                        "👋 輸入藥名或點一個快速範例，再按「🔍 查詢藥物」就能開始！您存下的筆記都會獨立保存在您自己的瀏覽器裡，不會和別人混在一起。",
                        "live",
                    )
                )

                # ===== 藥物類型與共通結構卡片 =====
                class_card_html = gr.HTML(value=render_class_card_html(None))

                with gr.Accordion("✏️ 修改藥物類型、共通結構，或自己上傳圖片", open=False):
                    with gr.Row():
                        with gr.Column(scale=3):
                            drug_class_box = gr.Textbox(
                                label="藥物類型（例如：環利尿劑、胃藥、降血壓藥）",
                                placeholder="可自由修改分類名稱...",
                            )
                            class_text_box = gr.Textbox(
                                label="同類藥物的共通結構說明",
                                lines=3,
                                placeholder="寫下這類藥共同的特徵或重點...",
                            )
                            with gr.Row():
                                class_query_box = gr.Textbox(
                                    label="搜尋官方共通結構圖（輸入英文結構名，查不到就不會放圖）",
                                    placeholder="例如：3-sulfamoylbenzoic acid、1,4-benzodiazepine",
                                    scale=3,
                                )
                                class_fetch_btn = gr.Button("🔎 搜尋結構圖", variant="secondary", scale=1)
                        with gr.Column(scale=2):
                            class_upload_img = gr.Image(
                                label="自己上傳圖片（課本截圖、講義或手繪筆記，會自動壓縮保存）",
                                type="filepath",
                                height=195,
                            )
                            with gr.Row():
                                class_apply_upload_btn = gr.Button("🖼️ 使用這張圖片", variant="primary")
                                class_clear_img_btn = gr.Button("🗑️ 移除圖片", variant="secondary")

                with gr.Row(equal_height=False):
                    # 左側：主結構圖與基本資料
                    with gr.Column(scale=5):
                        main_img = gr.Image(
                            label="藥物完整結構圖（官方來源）",
                            type="filepath",
                            interactive=False,
                            height=360,
                        )
                        drug_info_html = gr.HTML(value=render_drug_info_html(None))

                    # 右側：拆解小結構圖 + 手動增刪
                    with gr.Column(scale=7):
                        gr.Markdown("### 🧩 拆解出來的小結構（附對照圖）")
                        substructures_html = gr.HTML(value=render_substructures_html([]))

                        with gr.Accordion("➕ 手動新增或移除小結構", open=False):
                            with gr.Row():
                                add_sub_name = gr.Textbox(
                                    label="結構名稱（英文查官方圖；若自傳圖片中英文皆可）",
                                    placeholder="例如：pyridine、piperazine、sulfonamide",
                                    scale=2,
                                )
                                add_sub_zh = gr.Textbox(
                                    label="中文名稱（選填）",
                                    placeholder="例如：吡啶環",
                                    scale=1,
                                )
                            with gr.Row():
                                add_sub_link = gr.Textbox(
                                    label="記憶聯想或備註（選填）",
                                    placeholder="例如：藥名中的字根對應這個環",
                                    scale=3,
                                )
                            with gr.Row():
                                add_sub_img = gr.Image(
                                    label="自己放結構圖片（選填：若 PubChem 找不到，或想放自己的截圖／手繪圖可直接上傳）",
                                    type="filepath",
                                    height=155,
                                    scale=3,
                                )
                                with gr.Column(scale=2):
                                    add_sub_allow_text = gr.Checkbox(
                                        label="查無官方圖時也允許純文字加入（不放圖）",
                                        value=False,
                                    )
                                    add_sub_btn = gr.Button("➕ 加入這個結構", variant="primary")

                            with gr.Row():
                                remove_sub_dropdown = gr.Dropdown(
                                    label="選擇要移除的小結構",
                                    choices=[],
                                    scale=3,
                                )
                                remove_sub_btn = gr.Button("🗑️ 移除這個結構", variant="secondary", scale=1)

                gr.Markdown("### 📝 字根聯想、記憶口訣與個人筆記")
                with gr.Tabs():
                    with gr.TabItem("📖 閱讀模式"):
                        preview_md = gr.Markdown("（查詢藥物後，這裡會顯示完整口訣與整理）")
                        note_images_preview_html = gr.HTML(value="")

                    with gr.TabItem("✏️ 編輯筆記（改完記得按下方儲存）"):
                        mnemonic_box = gr.Textbox(
                            label="🎯 記憶口訣",
                            lines=3,
                            placeholder="可以直接改成您自己最好背的口訣...",
                        )
                        letter_analysis_box = gr.Textbox(
                            label="🔤 字根與字母拆解",
                            lines=7,
                            placeholder="記錄藥名字首字根怎麼聯想到各個結構...",
                        )
                        sar_notes_box = gr.Textbox(
                            label="🧬 藥化重點與個人筆記",
                            lines=6,
                            placeholder="記錄常考陷阱、藥理特性或同類藥比較...",
                        )
                        correction_notes_box = gr.Textbox(
                            label="💡 給 AI 的筆記習慣提醒（選填，之後查新藥會照您的偏好寫）",
                            lines=2,
                            placeholder="例如：『以後查利尿劑，幫我多標出作用在腎小管的哪一段』",
                        )

                        gr.Markdown("#### 🖼️ 筆記附圖（可放課本截圖、PPT 或手繪筆記，可放多張）")
                        note_images_edit_html = gr.HTML(value=render_note_images_html([], empty_hint=True))
                        with gr.Row():
                            note_img_upload = gr.Image(
                                label="選擇或拖曳要放進筆記的圖片",
                                type="filepath",
                                height=180,
                                scale=2,
                            )
                            with gr.Column(scale=2):
                                note_img_caption = gr.Textbox(
                                    label="圖片說明（選填，例如：SAR 重點、老師上課板書）",
                                    placeholder="寫一句說明方便之後複習...",
                                )
                                add_note_img_btn = gr.Button("➕ 加入這張圖片到筆記", variant="primary")
                                remove_note_img_dropdown = gr.Dropdown(
                                    label="選擇要移除的筆記附圖",
                                    choices=[],
                                )
                                remove_note_img_btn = gr.Button("🗑️ 移除這張圖片", variant="secondary")

                with gr.Row():
                    save_btn = gr.Button("💾 儲存我的筆記", variant="primary")

            # ==================== TAB 2 ====================
            with gr.TabItem("📒 我的藥物筆記本", id=1):
                stats_md = gr.Markdown("📒 正在讀取這台電腦瀏覽器的個人筆記...")

                with gr.Row():
                    mem_search = gr.Textbox(
                        label="搜尋筆記（可輸入藥名、藥物類型如『利尿劑』或口訣關鍵字）",
                        placeholder="輸入關鍵字搜尋...",
                        scale=3,
                    )
                    mem_only_corrected = gr.Checkbox(label="只看我編輯過的筆記", value=False, scale=1)
                    mem_refresh_btn = gr.Button("🔄 重新整理", scale=1)

                memory_table = gr.Dataframe(
                    headers=["藥物名稱", "藥物類型", "小結構數", "包含結構", "狀態", "口訣摘要", "最後更新"],
                    value=[],
                    interactive=False,
                    wrap=True,
                )

                with gr.Row():
                    mem_select_dropdown = gr.Dropdown(
                        label="選擇藥物",
                        choices=[],
                        value=None,
                        scale=3,
                    )
                    mem_load_btn = gr.Button("📂 打開並編輯", variant="primary", scale=1)
                    mem_delete_btn = gr.Button("🗑️ 刪除", variant="secondary", scale=1)

                mem_action_msg = gr.Markdown("")

                gr.Markdown("### 📦 備份與換電腦搬家")
                with gr.Row():
                    with gr.Column():
                        export_btn = gr.Button("📤 匯出筆記檔（備份或傳給同學）", variant="secondary")
                        export_file = gr.File(label="下載匯出的筆記檔")
                        export_msg = gr.Markdown("")
                    with gr.Column():
                        import_file = gr.File(label="上傳筆記檔（.json）", file_types=[".json"])
                        import_btn = gr.Button("📥 匯入並合併到我的筆記本", variant="secondary")
                        import_msg = gr.Markdown("")

            # ==================== TAB 3 ====================
            with gr.TabItem("📖 常見結構小字典", id=2):
                gr.Markdown(
                    "收錄 60+ 個國考最常出現的環系與官能基，隨時可以查中文名、重點說明並看結構圖複習。"
                )
                with gr.Row():
                    dict_cat = gr.Dropdown(label="分類篩選", choices=dict_categories, value="全部", scale=1)
                    dict_kw = gr.Textbox(label="搜尋關鍵字", placeholder="例如：pyridine、胃藥、利尿劑", scale=2)
                    dict_filter_btn = gr.Button("🔎 篩選", scale=1)

                with gr.Row():
                    with gr.Column(scale=7):
                        dict_table = gr.Dataframe(
                            headers=["英文名稱", "中文名稱", "分類", "考試重點"],
                            value=init_dict_rows,
                            interactive=False,
                            wrap=True,
                        )
                    with gr.Column(scale=5):
                        dict_select = gr.Dropdown(
                            label="選擇想看圖片的結構",
                            choices=init_dict_choices,
                            value=init_dict_choices[0] if init_dict_choices else None,
                        )
                        dict_preview_btn = gr.Button("🔬 查看結構圖", variant="primary")
                        dict_preview_img = gr.Image(label="結構圖預覽", type="filepath", interactive=False, height=260)
                        dict_preview_md = gr.Markdown("")

        # ==================== 事件綁定 ====================

        # 頁面載入完成後，自動讀取這位訪客自己瀏覽器裡的筆記本
        demo.load(
            fn=handle_refresh_memory,
            inputs=[user_store, mem_search, mem_only_corrected],
            outputs=[memory_table, mem_select_dropdown, stats_md],
        )

        analyze_outputs = [
            current_record_state,
            status_html,
            class_card_html,
            drug_class_box,
            class_text_box,
            class_query_box,
            class_upload_img,
            main_img,
            drug_info_html,
            substructures_html,
            remove_sub_dropdown,
            preview_md,
            letter_analysis_box,
            mnemonic_box,
            sar_notes_box,
            correction_notes_box,
            note_images_preview_html,
            note_images_edit_html,
            remove_note_img_dropdown,
            note_img_upload,
        ]

        analyze_btn.click(
            fn=lambda st, q, k, m: run_analyze(st, q, k, m, force_regenerate=False),
            inputs=[user_store, drug_input, api_key_input, model_select],
            outputs=analyze_outputs,
        )
        drug_input.submit(
            fn=lambda st, q, k, m: run_analyze(st, q, k, m, force_regenerate=False),
            inputs=[user_store, drug_input, api_key_input, model_select],
            outputs=analyze_outputs,
        )
        regen_btn.click(
            fn=lambda st, q, k, m: run_analyze(st, q, k, m, force_regenerate=True),
            inputs=[user_store, drug_input, api_key_input, model_select],
            outputs=analyze_outputs,
        )

        # 即時同步編輯區與預覽
        for box in (drug_class_box, class_text_box):
            box.change(
                fn=handle_update_class_text_preview,
                inputs=[current_record_state, drug_class_box, class_text_box],
                outputs=[current_record_state, class_card_html],
            )
            box.change(
                fn=_render_preview_markdown,
                inputs=[drug_class_box, class_text_box, letter_analysis_box, mnemonic_box, sar_notes_box],
                outputs=preview_md,
            )

        for box in (letter_analysis_box, mnemonic_box, sar_notes_box):
            box.change(
                fn=_render_preview_markdown,
                inputs=[drug_class_box, class_text_box, letter_analysis_box, mnemonic_box, sar_notes_box],
                outputs=preview_md,
            )

        # 藥物類型共通結構圖操作
        class_fetch_btn.click(
            fn=handle_fetch_class_pubchem_image,
            inputs=[current_record_state, drug_class_box, class_text_box, class_query_box],
            outputs=[current_record_state, status_html, class_card_html],
        )
        class_apply_upload_btn.click(
            fn=handle_apply_custom_class_image,
            inputs=[current_record_state, drug_class_box, class_text_box, class_upload_img],
            outputs=[current_record_state, status_html, class_card_html],
        )
        class_clear_img_btn.click(
            fn=handle_clear_class_image,
            inputs=[current_record_state, drug_class_box, class_text_box],
            outputs=[current_record_state, status_html, class_card_html, class_upload_img],
        )

        # 手動增刪子結構
        add_sub_btn.click(
            fn=handle_add_substructure,
            inputs=[current_record_state, add_sub_name, add_sub_zh, add_sub_link, add_sub_img, add_sub_allow_text],
            outputs=[
                current_record_state,
                status_html,
                drug_info_html,
                substructures_html,
                remove_sub_dropdown,
                add_sub_name,
                add_sub_zh,
                add_sub_link,
                add_sub_img,
            ],
        )
        remove_sub_btn.click(
            fn=handle_remove_substructure,
            inputs=[current_record_state, remove_sub_dropdown],
            outputs=[
                current_record_state,
                status_html,
                drug_info_html,
                substructures_html,
                remove_sub_dropdown,
            ],
        )

        # 筆記附圖增刪
        add_note_img_btn.click(
            fn=handle_add_note_image,
            inputs=[current_record_state, note_img_upload, note_img_caption],
            outputs=[
                current_record_state,
                status_html,
                note_images_preview_html,
                note_images_edit_html,
                remove_note_img_dropdown,
                note_img_upload,
                note_img_caption,
            ],
        )
        remove_note_img_btn.click(
            fn=handle_remove_note_image,
            inputs=[current_record_state, remove_note_img_dropdown],
            outputs=[
                current_record_state,
                status_html,
                note_images_preview_html,
                note_images_edit_html,
                remove_note_img_dropdown,
            ],
        )

        # 儲存筆記至該使用者的瀏覽器 BrowserState
        save_btn.click(
            fn=handle_save_correction,
            inputs=[
                user_store,
                current_record_state,
                drug_class_box,
                class_text_box,
                class_query_box,
                letter_analysis_box,
                mnemonic_box,
                sar_notes_box,
                correction_notes_box,
                mem_search,
                mem_only_corrected,
            ],
            outputs=[
                user_store,
                current_record_state,
                status_html,
                class_card_html,
                preview_md,
                memory_table,
                mem_select_dropdown,
                stats_md,
            ],
        )

        # Tab 2: 我的筆記本
        mem_refresh_btn.click(
            fn=handle_refresh_memory,
            inputs=[user_store, mem_search, mem_only_corrected],
            outputs=[memory_table, mem_select_dropdown, stats_md],
        )
        mem_search.submit(
            fn=handle_refresh_memory,
            inputs=[user_store, mem_search, mem_only_corrected],
            outputs=[memory_table, mem_select_dropdown, stats_md],
        )
        mem_only_corrected.change(
            fn=handle_refresh_memory,
            inputs=[user_store, mem_search, mem_only_corrected],
            outputs=[memory_table, mem_select_dropdown, stats_md],
        )
        mem_load_btn.click(
            fn=handle_load_from_memory,
            inputs=[user_store, mem_select_dropdown],
            outputs=[main_tabs, drug_input] + analyze_outputs,
        )
        mem_delete_btn.click(
            fn=handle_delete_from_memory,
            inputs=[user_store, mem_select_dropdown, mem_search, mem_only_corrected],
            outputs=[user_store, mem_action_msg, memory_table, mem_select_dropdown, stats_md],
        )
        export_btn.click(fn=handle_export_json, inputs=[user_store], outputs=[export_file, export_msg])
        import_btn.click(
            fn=handle_import_json,
            inputs=[user_store, import_file, mem_search, mem_only_corrected],
            outputs=[user_store, import_msg, memory_table, mem_select_dropdown, stats_md],
        )

        # Tab 3: 常見結構小字典
        dict_filter_btn.click(
            fn=handle_filter_dict,
            inputs=[dict_cat, dict_kw],
            outputs=[dict_table, dict_select],
        )
        dict_cat.change(
            fn=handle_filter_dict,
            inputs=[dict_cat, dict_kw],
            outputs=[dict_table, dict_select],
        )
        dict_kw.submit(
            fn=handle_filter_dict,
            inputs=[dict_cat, dict_kw],
            outputs=[dict_table, dict_select],
        )
        dict_preview_btn.click(
            fn=handle_preview_dict_item,
            inputs=[dict_select],
            outputs=[dict_preview_img, dict_preview_md],
        )

    return demo


def main() -> None:
    demo = build_app()
    light_theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
    ).set(
        body_background_fill="#f8fafc",
        body_background_fill_dark="#f8fafc",
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#ffffff",
        background_fill_secondary="#f8fafc",
        background_fill_secondary_dark="#f8fafc",
        block_background_fill="#ffffff",
        block_background_fill_dark="#ffffff",
        body_text_color="#1e293b",
        body_text_color_dark="#1e293b",
        body_text_color_subdued="#475569",
        body_text_color_subdued_dark="#475569",
        block_label_text_color="#334155",
        block_label_text_color_dark="#334155",
        block_title_text_color="#0f172a",
        block_title_text_color_dark="#0f172a",
        input_background_fill="#ffffff",
        input_background_fill_dark="#ffffff",
        input_border_color="#cbd5e1",
        input_border_color_dark="#cbd5e1",
        border_color_primary="#e2e8f0",
        border_color_primary_dark="#e2e8f0",
        button_secondary_background_fill="#f1f5f9",
        button_secondary_background_fill_dark="#f1f5f9",
        button_secondary_text_color="#1e293b",
        button_secondary_text_color_dark="#1e293b",
    )

    is_cloud = bool(os.getenv("RENDER") or os.getenv("SPACE_ID") or os.getenv("PORT"))
    launch_kwargs: Dict[str, Any] = {
        "server_name": os.getenv("GRADIO_SERVER_NAME", "0.0.0.0" if is_cloud else "127.0.0.1"),
        "server_port": int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860"))),
        "inbrowser": False,
    }
    if is_cloud:
        launch_kwargs["max_threads"] = 10
    try:
        demo.launch(theme=light_theme, css=CUSTOM_CSS, head=FORCE_LIGHT_HEAD, **launch_kwargs)
    except TypeError:
        demo.css = CUSTOM_CSS
        demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
