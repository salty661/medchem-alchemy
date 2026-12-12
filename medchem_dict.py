"""
藥學系國考藥化常見環系、雜環與官能基字典 (Medicinal Chemistry Substructure Dictionary)

設計理念：
- 從 PubChem 官方回傳的 IUPAC Name 中，用精準的正則規則比對真實出現的環系與官能基。
- 每個條目都對應一個「PubChem 可查證的真實化合物名稱」(pubchem_query)，
  由 PubChem PUG REST API 直接抓取正確的 2D 化學結構圖，徹底避免 AI 自行畫圖產生的結構幻覺。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class SubstructureSpec:
    key: str
    display_name: str
    zh_name: str
    pubchem_query: str
    category: str
    iupac_patterns: tuple[str, ...]
    medchem_note: str


# 依照「較特定/融合環優先、單環/官能基在後」排列，避免誤判與重複
MEDCHEM_SUBSTRUCTURES: List[SubstructureSpec] = [
    # ==================== 融合雜環 / 特殊核心骨架 ====================
    SubstructureSpec(
        key="beta-lactam",
        display_name="Beta-lactam (Azetidin-2-one)",
        zh_name="β-內醯胺環",
        pubchem_query="2-azetidinone",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(
            r"azetidin-2-one",
            r"oxoazetidin",
            r"7-oxo-4-thia-1-azabicyclo",
            r"8-oxo-5-thia-1-azabicyclo",
            r"7-oxo-1-azabicyclo",
            r"4-oxo-1-azabicyclo",
        ),
        medchem_note="Penicillins、Cephalosporins、Carbapenems、Monobactams 的抗菌核心，四員環張力高、具醯化 PBP 活性。",
    ),
    SubstructureSpec(
        key="benzodiazepine",
        display_name="1,4-Benzodiazepine",
        zh_name="苯二氮平環",
        pubchem_query="1,4-benzodiazepine",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"1,4-benzodiazepin", r"benzodiazepin"),
        medchem_note="BZD 類鎮靜安眠藥（-zepam / -zolam）骨架，作用於 GABA-A 受體增進 Cl⁻ 通透。",
    ),
    SubstructureSpec(
        key="phenothiazine",
        display_name="Phenothiazine",
        zh_name="吩噻嗪環",
        pubchem_query="phenothiazine",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"phenothiazin",),
        medchem_note="第一代抗精神病藥（Chlorpromazine 等）與抗組織胺（Promethazine）三環母核，含 S 與 N。",
    ),
    SubstructureSpec(
        key="dibenzazepine",
        display_name="Dibenzazepine",
        zh_name="二苯并氮雜環",
        pubchem_query="5H-dibenz[b,f]azepine",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"benzo\[b\]\[1\]benzazepin", r"dibenz\[b,f\]azepin", r"dibenzazepin"),
        medchem_note="三環抗鬱劑（Imipramine）與抗癲癇藥（Carbamazepine）的典型三環骨架。",
    ),
    SubstructureSpec(
        key="benzimidazole",
        display_name="Benzimidazole",
        zh_name="苯并咪唑環",
        pubchem_query="benzimidazole",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"benzimidazol",),
        medchem_note="常見於 PPI（-prazole，如 Omeprazole）、ARB（Candesartan/Telmisartan）及驅蟲藥（Albendazole）。",
    ),
    SubstructureSpec(
        key="benzothiazole",
        display_name="Benzothiazole",
        zh_name="苯并噻唑環",
        pubchem_query="benzothiazole",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"benzothiazol",),
        medchem_note="含硫與氮的雙環芳香系統，見於 Riluzole、Pramipexole 類似結構及部分利尿劑。",
    ),
    SubstructureSpec(
        key="benzoxazole",
        display_name="Benzoxazole",
        zh_name="苯并噁唑環",
        pubchem_query="benzoxazole",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"benzoxazol",),
        medchem_note="含氧與氮的雙環芳香雜環，見於 Chlorzoxazone 等藥物。",
    ),
    SubstructureSpec(
        key="benzofuran",
        display_name="Benzofuran",
        zh_name="苯并呋喃環",
        pubchem_query="benzofuran",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"benzofuran",),
        medchem_note="見於抗心律不整藥 Amiodarone、Dronedarone 與抗黴菌藥 Griseofulvin。",
    ),
    SubstructureSpec(
        key="indole",
        display_name="Indole",
        zh_name="吲哚環",
        pubchem_query="indole",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"(?<!ox)indol(?!in)",),
        medchem_note="色胺酸/血清素母核，常見於 Indomethacin、Triptans（偏頭痛藥）、Ondansetron、Reserpine。",
    ),
    SubstructureSpec(
        key="isoquinoline",
        display_name="Isoquinoline",
        zh_name="異喹啉環",
        pubchem_query="isoquinoline",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"isoquinolin",),
        medchem_note="生物鹼重要母核，見於 Papaverine、Praziquantel、Atracurium。",
    ),
    SubstructureSpec(
        key="quinoline",
        display_name="Quinoline",
        zh_name="喹啉環",
        pubchem_query="quinoline",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"(?<!iso)quinolin", r"quinolon"),
        medchem_note="Fluoroquinolone 抗生素（-floxacin）、抗瘧藥（Chloroquine、Quinine）及 Montelukast 常見骨架。",
    ),
    SubstructureSpec(
        key="quinazoline",
        display_name="Quinazoline",
        zh_name="喹唑啉環",
        pubchem_query="quinazoline",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"quinazolin",),
        medchem_note="α1 阻斷劑（-zosin，如 Prazosin/Terazosin）與 EGFR 標靶藥（Gefitinib/Erlotinib）核心。",
    ),
    SubstructureSpec(
        key="quinoxaline",
        display_name="Quinoxaline",
        zh_name="喹喔啉環",
        pubchem_query="quinoxaline",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"quinoxalin",),
        medchem_note="雙氮融合雙環系統，見於 Brimonidine（青光眼 α2 致效劑）等。",
    ),
    SubstructureSpec(
        key="xanthine",
        display_name="Xanthine",
        zh_name="黃嘌呤環",
        pubchem_query="xanthine",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"3,7-dihydropurine-2,6-dione", r"2,3,6,7-tetrahydropurine-2,6-dione", r"xanthin"),
        medchem_note="甲基黃嘌呤類（Caffeine、Theophylline、Pentoxifylline）母核，抑制 PDE 與拮抗腺苷受體。",
    ),
    SubstructureSpec(
        key="purine",
        display_name="Purine",
        zh_name="嘌呤環",
        pubchem_query="purine",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"purin",),
        medchem_note="核酸鹼基母核，見於抗病毒藥（Acyclovir）、抗代謝藥（6-MP、Azathioprine）與痛風藥。",
    ),
    SubstructureSpec(
        key="pteridine",
        display_name="Pteridine",
        zh_name="喋啶環",
        pubchem_query="pteridine",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"pteridin",),
        medchem_note="葉酸核心骨架，見於葉酸拮抗劑 Methotrexate 與保鉀利尿劑 Triamterene。",
    ),
    SubstructureSpec(
        key="coumarin",
        display_name="Coumarin (Chromen-2-one)",
        zh_name="香豆素環",
        pubchem_query="coumarin",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"chromen-2-one", r"2-oxochromen", r"coumarin"),
        medchem_note="抗凝血藥 Warfarin 的經典骨架，抑制維生素 K 環氧化物還原酶（VKORC1）。",
    ),
    SubstructureSpec(
        key="barbituric_acid",
        display_name="Barbituric Acid",
        zh_name="巴比妥酸環",
        pubchem_query="barbituric acid",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"1,3-diazinane-2,4,6-trione", r"pyrimidine-2,4,6-trione", r"barbitur"),
        medchem_note="巴比妥類（-barbital）母核，C5 雙取代為活性必須條件，酸性來自烯醇互變異構。",
    ),
    SubstructureSpec(
        key="hydantoin",
        display_name="Hydantoin",
        zh_name="乙內醯脲環",
        pubchem_query="hydantoin",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"imidazolidine-2,4-dione", r"hydantoin"),
        medchem_note="抗癲癇藥 Phenytoin（5,5-diphenylhydantoin）與尿道抗菌藥 Nitrofurantoin 骨架。",
    ),
    SubstructureSpec(
        key="oxazolidinone",
        display_name="2-Oxazolidinone",
        zh_name="噁唑烷酮環",
        pubchem_query="2-oxazolidinone",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"oxazolidin-2-one", r"2-oxo-1,3-oxazolidin", r"oxazolidinon"),
        medchem_note="Linezolid、Tedizolid 抗生素及抗凝血藥 Rivaroxaban 常見五員環。",
    ),
    SubstructureSpec(
        key="thiazolidinedione",
        display_name="Thiazolidinedione (TZD)",
        zh_name="噻唑烷二酮環",
        pubchem_query="2,4-thiazolidinedione",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"1,3-thiazolidine-2,4-dione", r"thiazolidine-2,4-dione", r"thiazolidinedion"),
        medchem_note="降血糖藥 Glitazones（Pioglitazone、Rosiglitazone）的 PPAR-γ 活性酸性頭基。",
    ),
    SubstructureSpec(
        key="tropane",
        display_name="Tropane",
        zh_name="托烷雙環",
        pubchem_query="tropane",
        category="核心雜環 (Heterocycle)",
        iupac_patterns=(r"8-methyl-8-azabicyclo\[3\.2\.1\]octan", r"8-azabicyclo\[3\.2\.1\]octan", r"tropan"),
        medchem_note="抗膽鹼藥（Atropine、Scopolamine、Ipratropium、Tiotropium）與 Cocaine 的橋環核心。",
    ),
    SubstructureSpec(
        key="adamantane",
        display_name="Adamantane",
        zh_name="金剛烷籠狀骨架",
        pubchem_query="adamantane",
        category="脂肪/多環 (Carbocycle)",
        iupac_patterns=(r"adamantan", r"tricyclo\[3\.3\.1\.1"),
        medchem_note="高親脂籠狀結構，見於抗流感/帕金森藥 Amantadine、失智藥 Memantine、DPP-4 抑制劑 Vildagliptin。",
    ),
    SubstructureSpec(
        key="steroid",
        display_name="Steroid Core (Gonane)",
        zh_name="類固醇四環母核",
        pubchem_query="gonane",
        category="脂肪/多環 (Carbocycle)",
        iupac_patterns=(r"cyclopenta\[a\]phenanthren", r"\bpregn-", r"\bandrost-", r"\bestr-"),
        medchem_note="6-6-6-5 環戊烷多氫菲核心，見於糖皮質素、性荷爾蒙、Spironolactone 與強心苷。",
    ),

    # ==================== 六員雜環 ====================
    SubstructureSpec(
        key="dihydropyridine",
        display_name="1,4-Dihydropyridine (DHP)",
        zh_name="二氫吡啶環",
        pubchem_query="1,4-dihydropyridine",
        category="六員雜環 (6-Membered Heterocycle)",
        iupac_patterns=(r"dihydropyridin",),
        medchem_note="鈣離子通道阻斷劑（-dipine，如 Amlodipine、Nifedipine）的核心，對血管選擇性高。",
    ),
    SubstructureSpec(
        key="pyridine",
        display_name="Pyridine",
        zh_name="吡啶環",
        pubchem_query="pyridine",
        category="六員雜環 (6-Membered Heterocycle)",
        iupac_patterns=(r"(?<!dihydro)pyridin", r"pyridyl"),
        medchem_note="含 1 個 sp² 鹼性氮的六員芳香環，常見於 PPI、Isoniazid、Niacin、Chlorpheniramine、Pioglitazone。",
    ),
    SubstructureSpec(
        key="pyrimidine",
        display_name="Pyrimidine",
        zh_name="嘧啶環",
        pubchem_query="pyrimidine",
        category="六員雜環 (6-Membered Heterocycle)",
        iupac_patterns=(r"pyrimidin",),
        medchem_note="1,3-雙氮六員芳香環，見於 5-FU、Trimethoprim、Rosuvastatin、Imatinib、Minoxidil。",
    ),
    SubstructureSpec(
        key="pyrazine",
        display_name="Pyrazine",
        zh_name="吡嗪環",
        pubchem_query="pyrazine",
        category="六員雜環 (6-Membered Heterocycle)",
        iupac_patterns=(r"pyrazin",),
        medchem_note="1,4-雙氮六員芳香環，見於抗結核藥 Pyrazinamide、Amiloride、Glipizide。",
    ),
    SubstructureSpec(
        key="pyridazine",
        display_name="Pyridazine",
        zh_name="噠嗪環",
        pubchem_query="pyridazine",
        category="六員雜環 (6-Membered Heterocycle)",
        iupac_patterns=(r"pyridazin",),
        medchem_note="1,2-雙氮六員芳香環，見於 Hydralazine（酞嗪類）、Sulfamethoxypyridazine。",
    ),
    SubstructureSpec(
        key="piperazine",
        display_name="Piperazine",
        zh_name="哌嗪環",
        pubchem_query="piperazine",
        category="六員雜環 (6-Membered Heterocycle)",
        iupac_patterns=(r"piperazin",),
        medchem_note="1,4-雙氮飽和六員環，常見於 Ciprofloxacin（C7 取代基）、Cetirizine、Sildenafil、Imatinib、Aripiprazole。",
    ),
    SubstructureSpec(
        key="piperidine",
        display_name="Piperidine",
        zh_name="哌啶環",
        pubchem_query="piperidine",
        category="六員雜環 (6-Membered Heterocycle)",
        iupac_patterns=(r"piperidin",),
        medchem_note="含 1 個氮的飽和六員環，常見於 Fentanyl、Meperidine、Haloperidol、Loratadine、Donepezil。",
    ),
    SubstructureSpec(
        key="morpholine",
        display_name="Morpholine",
        zh_name="嗎啉環",
        pubchem_query="morpholine",
        category="六員雜環 (6-Membered Heterocycle)",
        iupac_patterns=(r"morpholin",),
        medchem_note="含 O 與 N 的飽和六員環（極性佳、改善水溶性），見於 Timolol、Linezolid、Gefitinib、Moclobemide。",
    ),

    # ==================== 五員雜環 ====================
    SubstructureSpec(
        key="tetrazole",
        display_name="Tetrazole",
        zh_name="四唑環",
        pubchem_query="1H-tetrazole",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"tetrazol",),
        medchem_note="經典的「羧酸生物電子等排體 (Bioisostere)」，具酸性（pKa ≈ 4.9），見於 ARB（Losartan/Valsartan）。",
    ),
    SubstructureSpec(
        key="triazole",
        display_name="1,2,4-Triazole",
        zh_name="三唑環",
        pubchem_query="1,2,4-triazole",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"triazol",),
        medchem_note="Azole 類抗黴菌藥（Fluconazole、Voriconazole、Itraconazole）配位 CYP51 血紅素鐵的關鍵環。",
    ),
    SubstructureSpec(
        key="imidazole",
        display_name="Imidazole",
        zh_name="咪唑環",
        pubchem_query="imidazole",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"(?<!benz)imidazol(?!idin|in)",),
        medchem_note="1,3-雙氮五員芳香環（組胺酸側鏈），見於 Cimetidine、Metronidazole、Ketoconazole、Losartan、Ondansetron。",
    ),
    SubstructureSpec(
        key="imidazoline",
        display_name="2-Imidazoline",
        zh_name="咪唑啉環",
        pubchem_query="2-imidazoline",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"imidazolin", r"4,5-dihydro-1H-imidazol"),
        medchem_note="α 腎上腺素受體作用劑常見環系，如 Clonidine（α2）、Oxymetazoline（α1 鼻塞藥）。",
    ),
    SubstructureSpec(
        key="pyrazole",
        display_name="Pyrazole",
        zh_name="吡唑環",
        pubchem_query="pyrazole",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"pyrazol(?!idin|in)",),
        medchem_note="1,2-雙氮五員芳香環，見於 COX-2 抑制劑 Celecoxib、Sildenafil、Allopurinol（吡唑并嘧啶）。",
    ),
    SubstructureSpec(
        key="isoxazole",
        display_name="Isoxazole",
        zh_name="異噁唑環",
        pubchem_query="isoxazole",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"isoxazol",),
        medchem_note="1,2-氧氮五員環，見於 Sulfamethoxazole、耐酶青黴素（Oxacillin、Dicloxacillin）、Leflunomide。",
    ),
    SubstructureSpec(
        key="oxazole",
        display_name="Oxazole",
        zh_name="噁唑環",
        pubchem_query="oxazole",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"(?<!is)(?<!benz)oxazol(?!idin)",),
        medchem_note="1,3-氧氮五員芳香環，見於 Oxaprozin（NSAID）等藥物。",
    ),
    SubstructureSpec(
        key="thiazole",
        display_name="Thiazole",
        zh_name="噻唑環",
        pubchem_query="thiazole",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"(?<!is)(?<!benz)thiazol(?!idin)",),
        medchem_note="1,3-硫氮五員芳香環（維生素 B1 核心），見於 Famotidine、Meloxicam、Cefdinir、Ritonavir。",
    ),
    SubstructureSpec(
        key="thiazolidine",
        display_name="Thiazolidine",
        zh_name="噻唑烷環",
        pubchem_query="thiazolidine",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"thiazolidin(?!e-2,4-dione|edion)",),
        medchem_note="飽和含硫氮五員環，見於 Penicillin 雙環系統（與 β-lactam 融合）。",
    ),
    SubstructureSpec(
        key="pyrrolidine",
        display_name="Pyrrolidine",
        zh_name="吡咯烷環",
        pubchem_query="pyrrolidine",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"pyrrolidin",),
        medchem_note="脯胺酸 (Proline) 五員飽和氮環，見於 ACEI（Captopril、Enalapril）、Clindamycin、Levetiracetam。",
    ),
    SubstructureSpec(
        key="pyrrole",
        display_name="Pyrrole",
        zh_name="吡咯環",
        pubchem_query="pyrrole",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"pyrrol(?!idin|in)",),
        medchem_note="含 1 個氮的五員芳香環，見於 Atorvastatin（核心五員環）、Ketorolac、Sunitinib。",
    ),
    SubstructureSpec(
        key="thiophene",
        display_name="Thiophene",
        zh_name="噻吩環",
        pubchem_query="thiophene",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"(?<!benzo)thiophen", r"thienyl"),
        medchem_note="苯環的經典生物電子等排體，見於 Clopidogrel、Olanzapine、Duloxetine、Tiotropium。",
    ),
    SubstructureSpec(
        key="tetrahydrofuran",
        display_name="Tetrahydrofuran (THF)",
        zh_name="四氫呋喃環",
        pubchem_query="tetrahydrofuran",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"tetrahydrofuran", r"oxolan"),
        medchem_note="飽和含氧五員環（核糖骨架），常見於核苷類抗病毒/抗癌藥與 Terazosin。",
    ),
    SubstructureSpec(
        key="furan",
        display_name="Furan",
        zh_name="呋喃環",
        pubchem_query="furan",
        category="五員雜環 (5-Membered Heterocycle)",
        iupac_patterns=(r"(?<!tetrahydro)(?<!benzo)furan", r"furfuryl"),
        medchem_note="含氧五員芳香環，見於 Furosemide（字首 Fur- 即來自 Furan！）、Ranitidine、Nitrofurantoin、Prazosin。",
    ),

    # ==================== 芳香環與碳環 ====================
    SubstructureSpec(
        key="biphenyl",
        display_name="Biphenyl",
        zh_name="聯苯環",
        pubchem_query="biphenyl",
        category="芳香/碳環 (Carbocycle)",
        iupac_patterns=(r"biphenyl", r"phenyl\]phenyl", r"phenylphenyl"),
        medchem_note="兩個苯環直接相連，是 ARB 類（Losartan、Valsartan、Irbesartan）與 Flurbiprofen 的標誌結構。",
    ),
    SubstructureSpec(
        key="naphthalene",
        display_name="Naphthalene",
        zh_name="萘環",
        pubchem_query="naphthalene",
        category="芳香/碳環 (Carbocycle)",
        iupac_patterns=(r"naphthalen", r"naphthyl"),
        medchem_note="雙苯融合芳香環，見於 Propranolol、Naproxen（字首 Nap- 即來自 Naphthalene！）、Duloxetine。",
    ),
    SubstructureSpec(
        key="catechol",
        display_name="Catechol (1,2-Dihydroxybenzene)",
        zh_name="兒茶酚環",
        pubchem_query="catechol",
        category="芳香/官能基 (Aromatic / FG)",
        iupac_patterns=(r"3,4-dihydroxyphenyl", r"benzene-1,2-diol", r"catechol"),
        medchem_note="鄰二酚結構，見於 Epinephrine、Norepinephrine、Dopamine、Dobutamine、Levodopa，易被 COMT 代謝且不耐口服。",
    ),
    SubstructureSpec(
        key="phenol",
        display_name="Phenol",
        zh_name="苯酚基",
        pubchem_query="phenol",
        category="芳香/官能基 (Aromatic / FG)",
        iupac_patterns=(r"hydroxyphenyl", r"(?<!iso)phenol"),
        medchem_note="具弱酸性與抗氧化/氫鍵能力，常見於 Acetaminophen、Morphine、Salbutamol、Amoxicillin、Propofol。",
    ),
    SubstructureSpec(
        key="aniline",
        display_name="Aniline",
        zh_name="苯胺基",
        pubchem_query="aniline",
        category="芳香/官能基 (Aromatic / FG)",
        iupac_patterns=(r"aminophenyl", r"anilino", r"aniline"),
        medchem_note="芳香胺結構，見於磺胺類抗生素（PABA 模擬物）、局麻藥（Procaine/Lidocaine 醯胺化）。",
    ),
    SubstructureSpec(
        key="benzene",
        display_name="Benzene / Phenyl Ring",
        zh_name="苯環 / 苯基",
        pubchem_query="benzene",
        category="芳香/碳環 (Carbocycle)",
        iupac_patterns=(r"benzene", r"phenyl", r"benzyl", r"benzoyl", r"phenoxy"),
        medchem_note="最常見的親脂性芳香環，可與受體產生 π-π 堆疊或疏水交互作用。",
    ),
    SubstructureSpec(
        key="cyclohexane",
        display_name="Cyclohexane",
        zh_name="環己烷",
        pubchem_query="cyclohexane",
        category="芳香/碳環 (Carbocycle)",
        iupac_patterns=(r"cyclohexan", r"cyclohexyl"),
        medchem_note="飽和六員脂肪環，提供高度親脂性與椅式構形，見於 Gabapentin、Tramadol、Glimepiride。",
    ),
    SubstructureSpec(
        key="cyclopentane",
        display_name="Cyclopentane",
        zh_name="環戊烷",
        pubchem_query="cyclopentane",
        category="芳香/碳環 (Carbocycle)",
        iupac_patterns=(r"cyclopentan", r"cyclopentyl"),
        medchem_note="飽和五員脂肪環，見於前列腺素類（PGE/PGF）與 Oseltamivir 相關骨架。",
    ),
    SubstructureSpec(
        key="cyclopropane",
        display_name="Cyclopropane",
        zh_name="環丙烷",
        pubchem_query="cyclopropane",
        category="芳香/碳環 (Carbocycle)",
        iupac_patterns=(r"cyclopropan", r"cyclopropyl"),
        medchem_note="具特殊電子性質的三員環，見於 Ciprofloxacin（N1 環丙基提升抗菌力）、Naltrexone、Abacavir。",
    ),

    # ==================== 重要藥化官能基 / 藥效團 ====================
    SubstructureSpec(
        key="sulfonamide",
        display_name="Sulfonamide",
        zh_name="磺醯胺基",
        pubchem_query="methanesulfonamide",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"sulfonamide", r"sulfamoyl", r"sulfonylamino", r"aminosulfonyl"),
        medchem_note="磺胺類抗生素、Thiazide/Loop 利尿劑（Furosemide、HCTZ）、Celecoxib 與 Acetazolamide 重要基團。",
    ),
    SubstructureSpec(
        key="sulfone",
        display_name="Sulfone (-SO2-)",
        zh_name="碸基",
        pubchem_query="dimethyl sulfone",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"(?<!amino)sulfonyl(?!amino|urea|carbamoyl)", r"sulfone"),
        medchem_note="強吸電子與氫鍵受體基團，見於 Dapsone、Etoricoxib、Rofecoxib、Sulbactam。",
    ),
    SubstructureSpec(
        key="sulfoxide",
        display_name="Sulfoxide (-S(=O)-)",
        zh_name="亞碸基",
        pubchem_query="dimethyl sulfoxide",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"sulfinyl", r"sulfoxide"),
        medchem_note="具手性中心的硫氧基團，是所有 PPI（Omeprazole/Esomeprazole）與 Sulindac、Modafinil 的關鍵橋接。",
    ),
    SubstructureSpec(
        key="biguanide",
        display_name="Biguanide",
        zh_name="雙胍基",
        pubchem_query="biguanide",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"imidodicarbonimidic diamide", r"diaminomethylidene.*guanidin", r"biguanid"),
        medchem_note="降血糖藥 Metformin（強鹼性、生理 pH 帶正電、不經肝代謝由腎排泄）與 Chlorhexidine 的核心。",
    ),
    SubstructureSpec(
        key="guanidine",
        display_name="Guanidine",
        zh_name="胍基",
        pubchem_query="guanidine",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"carbamimidamido", r"diaminomethylidene", r"guanidin"),
        medchem_note="高鹼性基團（pKa > 12，精胺酸側鏈），見於 Amiloride、Famotidine、Zanamivir、Streptomycin。",
    ),
    SubstructureSpec(
        key="urea",
        display_name="Urea",
        zh_name="脲基",
        pubchem_query="urea",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"carbamoylamino", r"ureido", r"(?<!sulfonyl)(?<!thio)urea"),
        medchem_note="具雙氫鍵供體與受體，見於磺醯脲類降血糖藥（Glyburide）、Sorafenib 與 Carmustine。",
    ),
    SubstructureSpec(
        key="carbamate",
        display_name="Carbamate",
        zh_name="胺基甲酸酯基",
        pubchem_query="methyl carbamate",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"carbamoyloxy", r"carbamate", r"oxycarbonylamino"),
        medchem_note="膽鹼酯酶抑制劑（Neostigmine、Physostigmine、Rivastigmine）與 Bethanechol 的核心基團。",
    ),
    SubstructureSpec(
        key="carboxylic_acid",
        display_name="Carboxylic Acid (-COOH)",
        zh_name="羧酸基",
        pubchem_query="acetic acid",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"oic acid", r"carboxylic acid", r"carboxy"),
        medchem_note="酸性基團（pKa 3-5），生理環境解離帶負電可與受體正電形成離子鍵，見於 NSAID、ACEI、Statin、β-lactam。",
    ),
    SubstructureSpec(
        key="amide",
        display_name="Amide (-CONH-)",
        zh_name="醯胺基",
        pubchem_query="acetamide",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"(?<!sulfon)amide\b", r"carbamoyl(?!oxy|amino)", r"acetamido", r"carboxamido", r"alkanamido"),
        medchem_note="比酯類更耐水解，常見於醯胺類局麻藥（Lidocaine、Bupivacaine）與 Acetaminophen。",
    ),
    SubstructureSpec(
        key="trifluoromethyl",
        display_name="Trifluoromethyl (-CF3)",
        zh_name="三氟甲基",
        pubchem_query="trifluoromethane",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"trifluoromethyl",),
        medchem_note="強吸電子且高度親脂，常作為代謝阻斷基團並提升穿透血腦障壁（BBB），見於 Fluoxetine、Celecoxib、Sitagliptin。",
    ),
    SubstructureSpec(
        key="nitro",
        display_name="Nitro Group (-NO2)",
        zh_name="硝基",
        pubchem_query="nitromethane",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"(?<!a)nitro(?=[a-z0-9\-])", r"\bnitro\b"),
        medchem_note="強吸電子基團，見於 Metronidazole（需還原活化）、Nitrofurantoin、Nifedipine、Chloramphenicol。",
    ),
    SubstructureSpec(
        key="nitrile",
        display_name="Nitrile / Cyano (-CN)",
        zh_name="氰基 / 腈基",
        pubchem_query="acetonitrile",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"carbonitrile", r"cyano", r"nitrile"),
        medchem_note="線性極性基團，見於 Verapamil、Citalopram、Letrozole、Anastrozole、Cimetidine（氰胍基）。",
    ),
    SubstructureSpec(
        key="methoxy",
        display_name="Methoxy (-OCH3)",
        zh_name="甲氧基",
        pubchem_query="dimethyl ether",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"methoxy",),
        medchem_note="推電子醚類取代基，常見於 Omeprazole、Codeine、Naproxen、Trimethoprim、Prazosin。",
    ),
    SubstructureSpec(
        key="phosphate",
        display_name="Phosphate / Phosphonate",
        zh_name="磷酸/膦酸基",
        pubchem_query="phosphoric acid",
        category="官能基/藥效團 (Functional Group)",
        iupac_patterns=(r"phosphon", r"phosphat", r"phosphoryl"),
        medchem_note="高極性帶負電基團，見於雙磷酸鹽骨鬆藥（Alendronate）、核苷酸前藥（Tenofovir）與水溶性前藥。",
    ),
]


def detect_substructures_from_iupac(iupac_name: str) -> List[tuple[SubstructureSpec, str]]:
    """
    掃描 PubChem 官方 IUPAC Name，回傳所有符合的 (SubstructureSpec, 實際比對到的片段文字)。
    """
    if not iupac_name:
        return []

    found: List[tuple[SubstructureSpec, str]] = []
    seen_keys: set[str] = set()

    for spec in MEDCHEM_SUBSTRUCTURES:
        if spec.key in seen_keys:
            continue
        for pattern in spec.iupac_patterns:
            match = re.search(pattern, iupac_name, flags=re.IGNORECASE)
            if match:
                found.append((spec, match.group(0)))
                seen_keys.add(spec.key)
                break

    return found


def find_spec_by_name(name: str) -> SubstructureSpec | None:
    """根據英文 key、display_name、pubchem_query 或中文名模糊查找內建字典條目。"""
    q = (name or "").strip().lower()
    if not q:
        return None
    for spec in MEDCHEM_SUBSTRUCTURES:
        if q in {
            spec.key.lower(),
            spec.pubchem_query.lower(),
            spec.display_name.lower(),
            spec.zh_name.lower(),
        }:
            return spec
    for spec in MEDCHEM_SUBSTRUCTURES:
        if q in spec.display_name.lower() or q in spec.pubchem_query.lower():
            return spec
    return None


# ==================== 常見藥物類型與共通結構字典 ====================

@dataclass(frozen=True)
class DrugClassSpec:
    drug_class: str  # 藥物類型（繁體中文 + 英文）
    common_structure_text: str  # 同類藥物共通結構 / 藥效團文字說明
    pubchem_query: str  # 若 PubChem 有對應單一母體結構才填寫；否則留空字串 ""（絕不硬放假圖）
    name_patterns: tuple[str, ...]  # 比對藥名（字尾/字首/代表藥名）


DRUG_CLASS_RULES: List[DrugClassSpec] = [
    DrugClassSpec(
        drug_class="質子幫浦抑制劑 (PPI / 胃食道逆流與潰瘍用藥)",
        common_structure_text="共通骨架為「Benzimidazole（苯并咪唑）+ Sulfoxide（亞碸橋 -CH2-S(=O)-）+ Pyridine（吡啶環）」，屬前驅藥，在胃壁細胞酸性環境重排成活性 Sulfenamide 共價抑制 H⁺/K⁺-ATPase。",
        pubchem_query="timoprazole",
        name_patterns=(r"prazole$",),
    ),
    DrugClassSpec(
        drug_class="血管收縮素 II 受體阻斷劑 (ARB / 降血壓藥)",
        common_structure_text="多數成員具有「聯苯四唑 (Biphenyl-tetrazole)」共通結構，其中四唑環（Tetrazole）作為羧酸的生物電子等排體，模擬 Angiotensin II 的酸性端。",
        pubchem_query="5-(2-phenylphenyl)-1H-tetrazole",
        name_patterns=(r"sartan$",),
    ),
    DrugClassSpec(
        drug_class="二氫吡啶類鈣離子通道阻斷劑 (DHP CCB / 降血壓藥)",
        common_structure_text="共通母核為「1,4-二氫吡啶環 (1,4-Dihydropyridine)」，C4 具取代苯環、C3/C5 為酯基，對血管平滑肌 L-type Ca²⁺ 通道具高度選擇性。",
        pubchem_query="1,4-dihydropyridine",
        name_patterns=(r"dipine$",),
    ),
    DrugClassSpec(
        drug_class="氟喹諾酮類抗生素 (Fluoroquinolone)",
        common_structure_text="共通骨架為「4-喹諾酮-3-羧酸 (4-Quinolone-3-carboxylic acid)」，C3 羧酸與 C4 酮基共同螯合 Mg²⁺ 以抑制細菌 DNA gyrase，C6 具氟原子（F）大幅提升穿透與活性。",
        pubchem_query="4-quinolone",
        name_patterns=(r"floxacin$",),
    ),
    DrugClassSpec(
        drug_class="苯二氮平類鎮靜安眠/抗焦慮藥 (Benzodiazepine, BZD)",
        common_structure_text="共通母核為「5-苯基-1,4-苯二氮平 (1,4-Benzodiazepine)」，C7 常接吸電子基（如 Cl、NO₂）增強對 GABA-A 受體的親和力。",
        pubchem_query="1,4-benzodiazepine",
        name_patterns=(r"zepam$", r"zolam$"),
    ),
    DrugClassSpec(
        drug_class="環利尿劑 (Loop Diuretic / 磺醯胺類利尿劑)",
        common_structure_text="多數屬於「5-磺醯胺基苯甲酸 (Sulfamoylbenzoic acid)」衍生物：苯環上具羧酸基 (-COOH) 與磺醯胺基 (-SO₂NH₂)，抑制亨利氏環粗上升支 NKCC2。",
        pubchem_query="3-sulfamoylbenzoic acid",
        name_patterns=(r"^furosemide$", r"^bumetanide$", r"^torsemide$"),
    ),
    DrugClassSpec(
        drug_class="噻嗪類利尿劑 (Thiazide Diuretic)",
        common_structure_text="共通母核為「苯并噻二嗪二氧化物 (1,2,4-Benzothiadiazine 1,1-dioxide)」搭配 C7 游離磺醯胺基 (-SO₂NH₂) 與 C6 吸電子基（Cl/CF₃），抑制遠曲小管 NCC。",
        pubchem_query="1,2,4-benzothiadiazine 1,1-dioxide",
        name_patterns=(r"thiazide$",),
    ),
    DrugClassSpec(
        drug_class="青黴素類 β-內醯胺抗生素 (Penicillin)",
        common_structure_text="共通母核為「6-胺基青黴烷酸 (6-APA)」，由四員 β-lactam 環與五員 Thiazolidine 環融合而成，高張力醯胺鍵為殺菌關鍵。",
        pubchem_query="6-aminopenicillanic acid",
        name_patterns=(r"cillin$",),
    ),
    DrugClassSpec(
        drug_class="頭孢菌素類 β-內醯胺抗生素 (Cephalosporin)",
        common_structure_text="共通母核為「7-胺基頭孢烷酸 (7-ACA)」，由四員 β-lactam 環與六員 Dihydrothiazine 環融合而成，對 β-內醯胺酶較青黴素穩定。",
        pubchem_query="7-aminocephalosporanic acid",
        name_patterns=(r"^cef", r"^ceph"),
    ),
    DrugClassSpec(
        drug_class="HMG-CoA 還原酶抑制劑 (Statin / 降血脂藥)",
        common_structure_text="共通藥效團為「3,5-二羥基庚酸側鏈 (3,5-Dihydroxyheptanoic acid)」或其閉環內酯前驅藥形式，模擬 HMG-CoA 過渡態，並連接大型親脂性環系（如 Pyrrole、Pyrimidine、Indole 或 Decalin）。",
        pubchem_query="",  # 具立體側鏈與多變核心，不硬放不具代表性的圖
        name_patterns=(r"statin$",),
    ),
    DrugClassSpec(
        drug_class="雙胍類降血糖藥 (Biguanide)",
        common_structure_text="共通核心為高鹼性「雙胍基 (Biguanide)」，生理 pH 下帶正電，活化 AMPK 減少肝臟糖質新生，不引起低血糖。",
        pubchem_query="biguanide",
        name_patterns=(r"^metformin$", r"^phenformin$", r"^buformin$"),
    ),
    DrugClassSpec(
        drug_class="噻唑烷二酮類降血糖藥 (TZD / Glitazone)",
        common_structure_text="共通酸性頭基為「2,4-噻唑烷二酮環 (2,4-Thiazolidinedione)」，與 PPAR-γ 核受體結合改善胰島素阻抗。",
        pubchem_query="2,4-thiazolidinedione",
        name_patterns=(r"glitazone$",),
    ),
    DrugClassSpec(
        drug_class="香豆素類口服抗凝血藥 (Coumarin / Vitamin K Antagonist)",
        common_structure_text="共通母核為「4-羥基香豆素 (4-Hydroxycoumarin)」，結構類似維生素 K 醌環，競爭性抑制 VKORC1。",
        pubchem_query="4-hydroxycoumarin",
        name_patterns=(r"^warfarin$", r"^acenocoumarol$", r"^phenprocoumon$"),
    ),
    DrugClassSpec(
        drug_class="巴比妥類鎮靜安眠/抗癲癇藥 (Barbiturate)",
        common_structure_text="共通母核為「巴比妥酸 (Barbituric acid / Pyrimidine-2,4,6-trione)」，C5 必須雙取代才具中樞抑制活性。",
        pubchem_query="barbituric acid",
        name_patterns=(r"barbital$",),
    ),
    DrugClassSpec(
        drug_class="乙內醯脲類抗癲癇藥 (Hydantoin)",
        common_structure_text="共通核心為「乙內醯脲五員環 (Hydantoin / Imidazolidine-2,4-dione)」，C5 雙芳基取代阻斷電壓閘控鈉離子通道。",
        pubchem_query="hydantoin",
        name_patterns=(r"^phenytoin$", r"^fosphenytoin$", r"^ethotoin$"),
    ),
    DrugClassSpec(
        drug_class="β 腎上腺素受體阻斷劑 (Beta-Blocker / 心血管用藥)",
        common_structure_text="共通藥效團為「芳氧丙醇胺側鏈 (Aryloxypropanolamine：Ar-O-CH₂-CH(OH)-CH₂-NH-R)」，通常以 S-型異構物活性為主，末端常接異丙基或三級丁基。",
        pubchem_query="",
        name_patterns=(r"olol$", r"alol$", r"ilol$"),
    ),
    DrugClassSpec(
        drug_class="血管收縮素轉換酶抑制劑 (ACEI / 降血壓藥)",
        common_structure_text="共通結構模擬勝肽末端：含「脯胺酸/吡咯烷羧酸 (Proline) 結構」搭配與 ACE 活性中心 Zn²⁺ 螯合的基團（巰基 -SH、二羧酸 -COOH 或膦酸基）。",
        pubchem_query="proline",
        name_patterns=(r"pril$", r"prilat$"),
    ),
    DrugClassSpec(
        drug_class="α1 腎上腺素受體阻斷劑 (Alpha-1 Blocker)",
        common_structure_text="代表類藥（-zosin）共通母核為「6,7-二甲氧基喹唑啉 (Quinazoline)」連接哌嗪環（Piperazine）與醯基側鏈。",
        pubchem_query="quinazoline",
        name_patterns=(r"zosin$",),
    ),
    DrugClassSpec(
        drug_class="Azole 類抗黴菌藥 (Antifungal Azole)",
        common_structure_text="共通藥效團為五員含氮「三唑環 (1,2,4-Triazole) 或咪唑環 (Imidazole)」，利用環上 sp² 氮原子配位真菌 CYP51 血紅素鐵以阻斷麥角固醇合成。",
        pubchem_query="1,2,4-triazole",
        name_patterns=(r"conazole$",),
    ),
    DrugClassSpec(
        drug_class="選擇性 COX-2 抑制劑 (Coxib / 消炎止痛藥)",
        common_structure_text="共通骨架為「1,2-二芳基五員雜環」，其中一苯環對位具「磺醯胺 (-SO₂NH₂) 或甲基碸 (-SO₂CH₃)」，專門伸入 COX-2 較寬敞的親水側袋。",
        pubchem_query="benzenesulfonamide",
        name_patterns=(r"coxib$",),
    ),
    DrugClassSpec(
        drug_class="5-HT1B/1D 受體致效劑 (Triptan / 偏頭痛用藥)",
        common_structure_text="共通骨架為「色胺/吲哚乙胺 (Tryptamine / Indole)」結構，模擬內生性血清素（Serotonin）收縮腦血管。",
        pubchem_query="tryptamine",
        name_patterns=(r"triptan$",),
    ),
    DrugClassSpec(
        drug_class="5-HT3 受體拮抗劑 (Setron / 止吐藥)",
        common_structure_text="共通結構多含「吲哚或咔唑芳香環 (Indole) + 羰基連接子 + 鹼性含氮環（如 Imidazole/Tropane）」，選擇性拮抗迷走神經 5-HT₃ 受體。",
        pubchem_query="indole",
        name_patterns=(r"setron$",),
    ),
    DrugClassSpec(
        drug_class="H2 組織胺受體拮抗劑 (H2 Blocker / 胃藥)",
        common_structure_text="共通三段式藥效團：「極性雜環（Imidazole / Furan / Thiazole）+ 含硫柔性四原子鏈 + 中性極性平面胍/脲類似基團」，因生理 pH 較不帶電而避免激動 H₂ 受體。",
        pubchem_query="",
        name_patterns=(r"tidine$",),
    ),
    DrugClassSpec(
        drug_class="吩噻嗪類藥物 (Phenothiazine / 抗精神病或抗組織胺藥)",
        common_structure_text="共通三環母核為「吩噻嗪環 (Phenothiazine)」，N10 接含氮碳鏈（抗精神病藥多為 3 碳鏈、抗組織胺多為 2 碳鏈）。",
        pubchem_query="phenothiazine",
        name_patterns=(r"promazine$", r"perazine$", r"phenazine$", r"^promethazine$"),
    ),
]


def detect_drug_class_by_name(drug_name: str) -> DrugClassSpec | None:
    """根據藥物英文名（字尾/字首/代表藥名）比對內建常見藥理分類與共通結構。"""
    cleaned = (drug_name or "").strip().lower()
    if not cleaned:
        return None
    for spec in DRUG_CLASS_RULES:
        for pat in spec.name_patterns:
            if re.search(pat, cleaned, flags=re.IGNORECASE):
                return spec
    return None

