"""
============================================================
LAPTOP RECOMMENDATION SYSTEM — NLP PIPELINE
============================================================
Pipeline:
  Stage 1 — NLP Preprocessing
  Stage 2 — NER + Intent Extraction
  Stage 3 — Domain Reasoning Layer
  Stage 4 — Semantic Embedding
  Stage 5 — FAISS Vector Retrieval
  Stage 6 — Adaptive Hybrid Ranking
  Stage 7 — Explainable Recommendation
============================================================
Yêu cầu:
  pip install pandas numpy scikit-learn faiss-cpu sentence-transformers underthesea
============================================================
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import math
import json
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from sentence_transformers import SentenceTransformer
import faiss
from underthesea import ner

# ─────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────

@dataclass
class NERResult:
    """Kết quả NER từ câu truy vấn"""
    budget_max: Optional[float] = None        # Ngân sách tối đa (VND)
    budget_min: Optional[float] = None        # Ngân sách tối thiểu (VND)
    ram_gb: Optional[int] = None              # Dung lượng RAM (GB)
    storage_gb: Optional[int] = None          # Dung lượng SSD (GB)
    screen_size: Optional[float] = None       # Kích thước màn hình (inch)
    refresh_rate: Optional[int] = None        # Tần số quét (Hz)
    weight_max_g: Optional[float] = None      # Cân nặng tối đa (gram)
    brand: Optional[str] = None               # Thương hiệu
    cpu_series: Optional[str] = None          # Dòng CPU (i5, i7, Ryzen 5...)
    gpu_keyword: Optional[str] = None         # GPU (RTX, GTX, tích hợp...)
    os_keyword: Optional[str] = None          # Hệ điều hành
    use_case: list = field(default_factory=list)  # Nhu cầu sử dụng

@dataclass
class IntentResult:
    """Intent người dùng"""
    primary: str = "general"       # gaming | office | student | design | general
    secondary: list = field(default_factory=list)
    price_sensitive: bool = False
    performance_focused: bool = False
    portability_focused: bool = False
    battery_focused: bool = False

@dataclass
class SemanticConstraints:
    """Ràng buộc semantic từ Domain Reasoning Layer"""
    min_ram: int = 0
    min_storage: int = 0
    require_discrete_gpu: bool = False
    require_high_refresh: bool = False
    max_weight_g: float = float('inf')
    min_battery_wh: float = 0
    preferred_brands: list = field(default_factory=list)
    preferred_cpu_tier: str = "any"  # budget | mid | high | any
    weights: dict = field(default_factory=dict)  # alpha, beta, gamma, delta


# ─────────────────────────────────────────────
# STAGE 1 — NLP PREPROCESSING
# ─────────────────────────────────────────────

class Stage1_Preprocessor:
    """
    Tiền xử lý văn bản tiếng Việt:
    - Lowercase
    - Remove punctuation (giữ số và đơn vị)
    - Normalize text (viết tắt, đồng nghĩa)
    - Tokenize
    """
    # Từ điển chuẩn hóa / đồng nghĩa
    NORMALIZATION_MAP = {
        # Ngân sách
        r"\bgiá rẻ\b": "budget",
        r"\btiết kiệm\b": "budget",
        r"\bgaming\b": "gaming",
        r"\bchơi game\b": "gaming",
        r"\bgame\b": "gaming",
        r"\bvăn phòng\b": "office",
        r"\bhọc tập\b": "student",
        r"\bsinh viên\b": "student",
        r"\bthiết kế\b": "design",
        r"\brender\b": "design",
        r"\bđồ họa\b": "design",
        r"\blập trình\b": "programming",
        r"\bcode\b": "programming",
        r"\bpin trâu\b": "long battery",
        r"\bpin lâu\b": "long battery",
        r"\bnhẹ\b": "lightweight",
        r"\bmỏng nhẹ\b": "lightweight",
        r"\bdi động\b": "lightweight",
        r"\bportable\b": "lightweight",
        # Đơn vị tiền
        r"\btriệu\b": "000000",
        r"\btr\b": "000000",
        r"\bk\b": "000",
        # RAM
        r"\b(\d+)\s*gb\s*ram\b": r"\1gb_ram",
        r"\bram\s*(\d+)\s*gb\b": r"\1gb_ram",
        # SSD
        r"\b(\d+)\s*gb\s*ssd\b": r"\1gb_ssd",
        r"\bssd\s*(\d+)\s*gb\b": r"\1gb_ssd",
        r"\b(\d+)\s*tb\s*ssd\b": lambda m: f"{int(m.group(1))*1024}gb_ssd",
    }

    def process(self, text: str) -> dict:
        original = text.strip()

        # 1. Lowercase
        text = text.lower().strip()

        # 2. Normalize trước khi remove punctuation
        text = self._normalize(text)

        # 3. Remove punctuation (giữ số, chữ, khoảng trắng, dấu %)
        text = re.sub(r"[^\w\s%_]", " ", text)

        # 4. Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # 5. Tokenize (đơn giản: split theo space)
        tokens = text.split()

        return {
            "original": original,
            "normalized": text,
            "tokens": tokens
        }

    def _normalize(self, text: str) -> str:
        for pattern, replacement in self.NORMALIZATION_MAP.items():
            if callable(replacement):
                text = re.sub(pattern, replacement, text)
            else:
                text = re.sub(pattern, replacement, text)
        return text


# ─────────────────────────────────────────────
# STAGE 2 — NER + INTENT EXTRACTION
# ─────────────────────────────────────────────

class Stage2_NER_Intent:
    """
    Rule-based NER cho domain laptop tiếng Việt.
    Entities được trích xuất:
    - Ngân sách (budget_min, budget_max)
    - RAM, SSD, màn hình, tần số quét, pin
    - Thương hiệu, CPU, GPU, OS
    - Use case (nhu cầu sử dụng)

    Intent Detection:
    - gaming | office | student | design | programming | general
    """

    # ── NER Patterns ──────────────────────────────────────────

    # Ngân sách: "dưới 20 triệu", "15-20tr", "tầm 15tr", "khoảng 20000000"
    BUDGET_PATTERNS = [
        # dưới / không quá / tối đa
        (r"(?:dưới|không quá|tối đa|under|max)\s*(\d+(?:[.,]\d+)?)\s*(triệu|tr|000000|đồng|vnd)?",
         "max"),
        # trên / từ / ít nhất
        (r"(?:trên|từ|ít nhất|trên|above|min)\s*(\d+(?:[.,]\d+)?)\s*(triệu|tr|000000|đồng|vnd)?",
         "min"),
        # tầm / khoảng / ~
        (r"(?:tầm|khoảng|around|~)\s*(\d+(?:[.,]\d+)?)\s*(triệu|tr|000000|đồng|vnd)?",
         "around"),
        # X - Y triệu (range)
        (r"(\d+(?:[.,]\d+)?)\s*(?:-|đến|to)\s*(\d+(?:[.,]\d+)?)\s*(triệu|tr|000000|đồng|vnd)?",
         "range"),
        # số đứng một mình + đơn vị
        (r"(\d+(?:[.,]\d+)?)\s*(triệu|tr)",
         "around"),
    ]

    # RAM
    RAM_PATTERNS = [
        r"(\d+)\s*gb[_\s]*ram",
        r"ram[_\s]*(\d+)\s*gb",
        r"(\d+)\s*gb\s+ram",
        r"ram\s+(\d+)",
    ]

    # SSD / Storage
    SSD_PATTERNS = [
        r"(\d+)\s*gb[_\s]*ssd",
        r"ssd[_\s]*(\d+)\s*gb",
        r"(\d+)\s*tb[_\s]*ssd",
        r"(\d+)\s*gb\s+(?:lưu trữ|storage|bộ nhớ)",
    ]

    # Màn hình
    SCREEN_PATTERNS = [
        r"(\d+(?:[.,]\d+)?)\s*(?:inch|\"|\"|in\b)",
        r"màn\s*(?:hình)?\s*(\d+(?:[.,]\d+)?)",
    ]

    # Tần số quét
    REFRESH_PATTERNS = [
        r"(\d+)\s*hz",
        r"(\d+)\s*hz\s*(?:refresh|tần số)",
    ]

    # Pin
    BATTERY_PATTERNS = [
        r"(\d+)\s*wh",
        r"(\d+)\s*whr",
    ]

    # Cân nặng
    WEIGHT_PATTERNS = [
        r"(?:dưới|không quá|nhẹ hơn|tối đa)\s*(\d+(?:[.,]\d+)?)\s*(kg|gram|g\b)",
        r"(?:khoảng|tầm)\s*(\d+(?:[.,]\d+)?)\s*(kg|gram|g\b)",
    ]

    # Thương hiệu
    BRANDS = {
        "lenovo": "Lenovo", "dell": "Dell", "hp": "HP", "asus": "Asus",
        "acer": "Acer", "msi": "MSI", "apple": "Apple", "lg": "LG",
        "samsung": "Samsung", "microsoft": "Microsoft", "gigabyte": "Gigabyte",
        "razer": "Razer", "huawei": "Huawei",
    }

    # CPU Series
    CPU_KEYWORDS = {
        r"\bi3\b|\bcore\s*i3\b": "i3",
        r"\bi5\b|\bcore\s*i5\b": "i5",
        r"\bi7\b|\bcore\s*i7\b": "i7",
        r"\bi9\b|\bcore\s*i9\b": "i9",
        r"\bryzen\s*3\b|\br3\b": "Ryzen 3",
        r"\bryzen\s*5\b|\br5\b": "Ryzen 5",
        r"\bryzen\s*7\b|\br7\b": "Ryzen 7",
        r"\bryzen\s*9\b|\br9\b": "Ryzen 9",
        r"\bceleron\b": "Celeron",
        r"\bpentium\b": "Pentium",
        r"\bm1\b|\bm2\b|\bm3\b|\bapple\s*silicon\b": "Apple Silicon",
    }

    # GPU
    GPU_KEYWORDS = {
        r"\brtx\s*\d+": "RTX",
        r"\bgtx\s*\d+": "GTX",
        r"\brx\s*\d+": "AMD RX",
        r"\bradeon\b": "AMD Radeon",
        r"\bnvidia\b": "NVIDIA",
        r"\bdiscrete\b|\brời\b|\bdgpu\b": "discrete",
        r"\btích hợp\b|\bigpu\b|\bintel\s*iris\b|\bintel\s*uhd\b": "integrated",
    }

    # OS
    OS_KEYWORDS = {
        r"\bwindows\b|\bwin\s*11\b|\bwin\s*10\b": "Windows",
        r"\bmacos\b|\bmac\s*os\b|\bapple\s*os\b": "macOS",
        r"\blinux\b|\bubuntu\b|\bfedora\b": "Linux",
        r"\bdos\b|\bfreedos\b": "FreeDOS",
    }

    # Intent keywords
    INTENT_KEYWORDS = {
        "gaming": ["gaming", "game", "chơi game", "fps", "esport", "rtx", "gtx",
                   "refresh", "144hz", "165hz", "240hz", "render game"],
        "office": ["văn phòng", "office", "word", "excel", "powerpoint",
                   "zoom", "họp online", "email", "công việc", "work"],
        "student": ["sinh viên", "student", "học tập", "học", "trường",
                    "đại học", "cao đẳng", "online", "lớp học"],
        "design": ["thiết kế", "design", "photoshop", "illustrator",
                   "premiere", "after effect", "đồ họa", "render", "3d",
                   "blender", "autocad", "figma", "color accuracy"],
        "programming": ["lập trình", "code", "coding", "programming",
                        "developer", "dev", "ide", "vscode", "terminal",
                        "docker", "compile", "build"],
    }

    def extract(self, preprocessed: dict) -> tuple[NERResult, IntentResult]:
        text = preprocessed["normalized"]
        original = preprocessed["original"].lower()

        ner = NERResult()
        intent = IntentResult()

        # ── NER ─────────────────────────────────────────────
        self._extract_budget(text, ner)
        self._extract_ram(text, ner)
        self._extract_storage(text, ner)
        self._extract_screen(text, ner)
        self._extract_refresh(text, ner)
        self._extract_weight(text, original, ner)
        self._extract_brand(text, original, ner)
        self._extract_cpu(text, original, ner)
        self._extract_gpu(text, original, ner)
        self._extract_os(text, original, ner)

        # ── Intent ──────────────────────────────────────────
        self._detect_intent(text, original, ner, intent)

        return ner, intent

    # ── Budget extraction ───────────────────────────────────
    def _extract_budget(self, text: str, ner: NERResult):
        for pattern, btype in self.BUDGET_PATTERNS:
            matches = re.findall(pattern, text)
            if matches:
                print("PATTERN:", pattern)
                print("TYPE:", btype)
                print("MATCHES:", matches)
            if not matches:
                continue
            for match in matches:
                if btype == "range" and len(match) == 3:
                    v1 = self._parse_money(match[0], match[2])
                    v2 = self._parse_money(match[1], match[2])
                    if v1 and v2:
                        ner.budget_min = min(v1, v2)
                        ner.budget_max = max(v1, v2)
                        return
                elif len(match) >= 2:
                    v = self._parse_money(match[0], match[1] if len(match) > 1 else "")
                    if v:
                        if btype == "max":
                            ner.budget_max = v
                        elif btype == "min":
                            ner.budget_min = v
                        elif btype == "around":
                            ner.budget_min = v * 0.85
                            ner.budget_max = v * 1.15
                        return

    def _parse_money(self, num_str: str, unit: str) -> Optional[float]:
        try:
            val = float(num_str.replace(",", "."))
            unit = unit.lower().strip()
            if unit in ("triệu", "tr"):
                val *= 1_000_000
            elif unit == "000000":
                val *= 1_000_000
            elif unit == "000":
                val *= 1_000
            # Nếu không có unit nhưng số nhỏ (<= 100), coi là triệu
            elif val <= 100 and unit not in ("đồng", "vnd", ""):
                val *= 1_000_000
            return val
        except:
            return None

    # ── RAM ─────────────────────────────────────────────────
    def _extract_ram(self, text: str, ner: NERResult):
        for pattern in self.RAM_PATTERNS:
            m = re.search(pattern, text)
            if m:
                ner.ram_gb = int(m.group(1))
                return

    # ── Storage ─────────────────────────────────────────────
    def _extract_storage(self, text: str, ner: NERResult):
        for pattern in self.SSD_PATTERNS:
            m = re.search(pattern, text)
            if m:
                val = int(m.group(1))
                if "tb" in pattern:
                    val *= 1024
                ner.storage_gb = val
                return

    # ── Screen ──────────────────────────────────────────────
    def _extract_screen(self, text: str, ner: NERResult):
        for pattern in self.SCREEN_PATTERNS:
            m = re.search(pattern, text)
            if m:
                try:
                    ner.screen_size = float(m.group(1).replace(",", "."))
                    return
                except:
                    pass

    # ── Refresh rate ────────────────────────────────────────
    def _extract_refresh(self, text: str, ner: NERResult):
        for pattern in self.REFRESH_PATTERNS:
            m = re.search(pattern, text)
            if m:
                ner.refresh_rate = int(m.group(1))
                return

    # ── Weight ──────────────────────────────────────────────
    def _extract_weight(self, text: str, original: str, ner: NERResult):
        for pattern in self.WEIGHT_PATTERNS:
            m = re.search(pattern, text)
            if m:
                try:
                    val = float(m.group(1).replace(",", "."))
                    unit = m.group(2).lower()
                    if unit == "kg":
                        val *= 1000  # convert to gram
                    ner.weight_max_g = val
                    return
                except:
                    pass
        # Implicit: nếu mention "nhẹ" hoặc "lightweight" → max 1.5kg
        if "lightweight" in text or "nhẹ" in original:
            ner.weight_max_g = 1800  # 1.8kg

    # ── Brand ────────────────────────────────────────────────
    def _extract_brand(self, text: str, original: str, ner: NERResult):
        combined = text + " " + original
        for keyword, brand_name in self.BRANDS.items():
            if re.search(r"\b" + keyword + r"\b", combined):
                ner.brand = brand_name
                return

    # ── CPU ──────────────────────────────────────────────────
    def _extract_cpu(self, text: str, original: str, ner: NERResult):
        combined = text + " " + original
        for pattern, cpu_name in self.CPU_KEYWORDS.items():
            if re.search(pattern, combined):
                ner.cpu_series = cpu_name
                return

    # ── GPU ──────────────────────────────────────────────────
    def _extract_gpu(self, text: str, original: str, ner: NERResult):
        combined = text + " " + original
        for pattern, gpu_name in self.GPU_KEYWORDS.items():
            if re.search(pattern, combined):
                ner.gpu_keyword = gpu_name
                return

    # ── OS ───────────────────────────────────────────────────
    def _extract_os(self, text: str, original: str, ner: NERResult):
        combined = text + " " + original
        for pattern, os_name in self.OS_KEYWORDS.items():
            if re.search(pattern, combined):
                ner.os_keyword = os_name
                return

    # ── Intent detection ─────────────────────────────────────
    def _detect_intent(self, text: str, original: str, ner: NERResult,
                       intent: IntentResult):
        combined = text + " " + original
        scores = {}

        for intent_type, keywords in self.INTENT_KEYWORDS.items():
            score = 0
            for kw in keywords:
                if kw in combined:
                    score += 1
            scores[intent_type] = score

        # GPU rời → gợi ý gaming/design
        if ner.gpu_keyword in ("RTX", "GTX", "discrete"):
            scores["gaming"] = scores.get("gaming", 0) + 2
            scores["design"] = scores.get("design", 0) + 1

        # Refresh rate cao → gaming
        if ner.refresh_rate and ner.refresh_rate >= 120:
            scores["gaming"] = scores.get("gaming", 0) + 2

        # Lightweight + no gpu → office/student
        if ner.weight_max_g and ner.weight_max_g <= 1500:
            scores["office"] = scores.get("office", 0) + 1
            scores["student"] = scores.get("student", 0) + 1

        # Chọn primary intent
        if max(scores.values(), default=0) == 0:
            intent.primary = "general"
        else:
            intent.primary = max(scores, key=scores.get)
            intent.secondary = [k for k, v in scores.items()
                                 if v > 0 and k != intent.primary]

        # Flags
        intent.price_sensitive = bool(
            ner.budget_max and ner.budget_max <= 15_000_000
            or "budget" in combined or "rẻ" in combined
        )
        intent.performance_focused = (
            intent.primary in ("gaming", "design", "programming")
        )
        intent.portability_focused = bool(
            ner.weight_max_g and ner.weight_max_g <= 1800
        )
        intent.battery_focused = (
            "long battery" in combined or "pin" in combined
        )


# ─────────────────────────────────────────────
# STAGE 3 — DOMAIN REASONING LAYER
# ─────────────────────────────────────────────

class Stage3_DomainReasoning:
    """
    Lớp tự thiết kế — chuyển intent + NER → semantic constraints + adaptive weights.
    Đây là phần logic nghiệp vụ (domain knowledge) cốt lõi.
    """

    # Weight presets theo intent
    # Score(q,p) = α·S_semantic + β·S_gpu + γ·S_price + δ·S_battery
    WEIGHT_PRESETS = {
        "gaming": {
            "alpha": 0.25,  # semantic
            "beta": 0.40,   # gpu
            "gamma": 0.15,  # price
            "delta": 0.10,  # battery
            "epsilon": 0.10 # portability
        },
        "office": {
            "alpha": 0.30,
            "beta": 0.05,
            "gamma": 0.25,
            "delta": 0.25,
            "epsilon": 0.15
        },
        "student": {
            "alpha": 0.30,
            "beta": 0.05,
            "gamma": 0.30,
            "delta": 0.20,
            "epsilon": 0.15
        },
        "design": {
            "alpha": 0.25,
            "beta": 0.35,
            "gamma": 0.15,
            "delta": 0.10,
            "epsilon": 0.15
        },
        "programming": {
            "alpha": 0.35,
            "beta": 0.10,
            "gamma": 0.20,
            "delta": 0.20,
            "epsilon": 0.15
        },
        "general": {
            "alpha": 0.40,
            "beta": 0.15,
            "gamma": 0.25,
            "delta": 0.10,
            "epsilon": 0.10
        },
    }

    # Min specs theo intent (nếu NER không chỉ định)
    SPEC_DEFAULTS = {
        "gaming": {"min_ram": 16, "min_storage": 512, "require_discrete_gpu": True,
                   "require_high_refresh": True, "max_weight_g": 2500},
        "design": {"min_ram": 16, "min_storage": 512, "require_discrete_gpu": True,
                   "max_weight_g": 2500},
        "office": {"min_ram": 8,  "min_storage": 256, "min_battery_wh": 45,
                   "max_weight_g": 2000},
        "student": {"min_ram": 8,  "min_storage": 256, "min_battery_wh": 40,
                    "max_weight_g": 1800},
        "programming": {"min_ram": 16, "min_storage": 512},
        "general": {"min_ram": 8,  "min_storage": 256},
    }

    def reason(self, ner: NERResult, intent: IntentResult) -> SemanticConstraints:
        sc = SemanticConstraints()
        defaults = self.SPEC_DEFAULTS.get(intent.primary, self.SPEC_DEFAULTS["general"])

        # Áp dụng defaults từ intent
        sc.min_ram = defaults.get("min_ram", 0)
        sc.min_storage = defaults.get("min_storage", 0)
        sc.require_discrete_gpu = defaults.get("require_discrete_gpu", False)
        sc.require_high_refresh = defaults.get("require_high_refresh", False)
        sc.max_weight_g = defaults.get("max_weight_g", float('inf'))
        sc.min_battery_wh = defaults.get("min_battery_wh", 0)

        # Override bằng NER nếu user chỉ định cụ thể
        if ner.ram_gb:
            sc.min_ram = max(sc.min_ram, ner.ram_gb)
        if ner.storage_gb:
            sc.min_storage = max(sc.min_storage, ner.storage_gb)
        if ner.gpu_keyword == "discrete":
            sc.require_discrete_gpu = True
        if ner.refresh_rate and ner.refresh_rate >= 120:
            sc.require_high_refresh = True
        if ner.weight_max_g:
            sc.max_weight_g = min(sc.max_weight_g, ner.weight_max_g)

        # Budget → điều chỉnh GPU requirement nếu budget thấp
        if ner.budget_max and ner.budget_max < 15_000_000 and sc.require_discrete_gpu:
            sc.require_discrete_gpu = False  # GPU rời < 15tr rất hiếm → relax

        # Preferred brand
        if ner.brand:
            sc.preferred_brands = [ner.brand]

        # Adaptive weights
        weights = self.WEIGHT_PRESETS.get(intent.primary, self.WEIGHT_PRESETS["general"]).copy()

        # Tinh chỉnh weights theo flags
        if intent.price_sensitive:
            weights["gamma"] = min(weights["gamma"] + 0.10, 0.50)
            weights["alpha"] = max(weights["alpha"] - 0.05, 0.10)

        if intent.portability_focused:
            weights["epsilon"] = min(weights["epsilon"] + 0.10, 0.40)
            weights["beta"] = max(weights["beta"] - 0.05, 0.05)

        if intent.battery_focused:
            weights["delta"] = min(weights["delta"] + 0.10, 0.40)

        # Normalize weights tổng = 1
        total = sum(weights.values())
        sc.weights = {k: v / total for k, v in weights.items()}

        return sc


# ─────────────────────────────────────────────
# DATA LOADER
# ─────────────────────────────────────────────

class LaptopDataLoader:

    REQUIRED_COLS = {
        "sku": "sku",
        "name": ["name", "tên"],
        "brand": ["brand", "thương hiệu"],
        "price": ["price", "giá"],
        "weight_g": ["Cân nặng (g)", "weight"],
        "ram_gb": ["Dung lượng RAM", "ram"],
        "storage_gb": ["Dung lượng SSD", "ssd"],
        "cpu_name": ["Tên CPU", "cpu"],
        "gpu": ["Đồ họa tích hợp", "gpu"],
        "refresh_rate": ["Tần số quét", "refresh"],
        "battery_wh": ["Công suất pin", "battery"],
        "os": ["Hệ điều hành (rút gọn)", "os"],
        "use_case": ["Nhu cầu"],
        "series": ["Series"],
    }

    def load(self, file_path: str):

        # ── XLSX SUPPORT ─────────────────────

        if file_path.endswith(".csv"):

            df = pd.read_csv(file_path)

        elif (
            file_path.endswith(".xlsx")
            or file_path.endswith(".xls")
        ):

            df = pd.read_excel(file_path)

        else:
            raise ValueError(
                "Chỉ hỗ trợ .csv .xlsx .xls"
            )

        df.columns = df.columns.str.strip()

        # ── MAP COLUMN ──────────────────────

        col_map = {}

        for target, sources in self.REQUIRED_COLS.items():

            if isinstance(sources, str):
                sources = [sources]

            for src in sources:

                matches = [
                    c for c in df.columns
                    if c.lower() == src.lower()
                ]

                if matches:
                    col_map[matches[0]] = target
                    break

        df = df.rename(columns=col_map)

        # ── DEFAULT COLUMNS ─────────────────

        for col in [
            "price",
            "weight_g",
            "ram_gb",
            "storage_gb",
            "refresh_rate",
            "battery_wh"
        ]:

            if col not in df.columns:
                df[col] = 0

        # ── CLEAN DATA ─────────────────────

        df["price"] = pd.to_numeric(
            df["price"],
            errors="coerce"
        ).fillna(0)

        df["weight_g"] = pd.to_numeric(
            df["weight_g"],
            errors="coerce"
        ).fillna(9999)

        df["battery_wh"] = (
            df["battery_wh"]
            .astype(str)
            .str.extract(r"(\d+)")[0]
        )

        df["battery_wh"] = pd.to_numeric(
            df["battery_wh"],
            errors="coerce"
        ).fillna(0)

        df["ram_gb"] = (
            df["ram_gb"]
            .astype(str)
            .str.extract(r"(\d+)")[0]
        )

        df["ram_gb"] = pd.to_numeric(
            df["ram_gb"],
            errors="coerce"
        ).fillna(0)

        df["storage_gb"] = (
            df["storage_gb"]
            .astype(str)
            .str.extract(r"(\d+)")[0]
        )

        df["storage_gb"] = pd.to_numeric(
            df["storage_gb"],
            errors="coerce"
        ).fillna(0)

        df["refresh_rate"] = (
            df["refresh_rate"]
            .astype(str)
            .str.extract(r"(\d+)")[0]
        )

        df["refresh_rate"] = pd.to_numeric(
            df["refresh_rate"],
            errors="coerce"
        ).fillna(60)

        # ── GPU ────────────────────────────

        gpu_col = df.get(
            "gpu",
            pd.Series([""] * len(df))
        )

        df["has_discrete_gpu"] = (
            gpu_col.astype(str)
            .str.lower()
            .apply(
                lambda x:
                not any(
                    kw in x
                    for kw in [
                        "intel",
                        "iris",
                        "uhd",
                        "integrated",
                        "tích hợp"
                    ]
                )
            )
        )

        # ── TEXT REPRESENTATION ────────────

        df["text_repr"] = df.apply(
            self._build_text_repr,
            axis=1
        )

        df = df.reset_index(drop=True)

        return df

    def _build_text_repr(self, row):

        parts = []

        for col in [
            "name",
            "brand",
            "cpu_name",
            "gpu",
            "use_case",
            "series",
            "os"
        ]:

            val = row.get(col, "")

            if pd.notna(val) and str(val).strip():
                parts.append(str(val).strip())

        parts.append(f"{row.get('ram_gb',0)}GB RAM")
        parts.append(f"{row.get('storage_gb',0)}GB SSD")
        parts.append(f"{row.get('refresh_rate',60)}Hz")

        return " | ".join(parts)
# ─────────────────────────────────────────────
# STAGE 4 — SEMANTIC EMBEDDING
# ─────────────────────────────────────────────

class Stage4_Embedder:
    """Tạo sentence embeddings bằng multilingual SentenceTransformer"""

    MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self):
        print(f"[Stage 4] Loading embedding model: {self.MODEL_NAME}")
        self.model = SentenceTransformer(self.MODEL_NAME)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True,
                                  show_progress_bar=False)

    def encode_query(self, query: str) -> np.ndarray:
        return self.model.encode([query], normalize_embeddings=True)[0]


# ─────────────────────────────────────────────
# STAGE 5 — FAISS VECTOR RETRIEVAL
# ─────────────────────────────────────────────

class Stage5_FAISS:
    """
    FAISS index cho semantic similarity search.
    cos(θ) = A·B / (‖A‖·‖B‖)
    Với normalized embeddings: cosine similarity = dot product
    """

    def __init__(self, embeddings: np.ndarray):
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner Product = cosine (normalized)
        self.index.add(embeddings.astype(np.float32))
        print(f"[Stage 5] FAISS index built: {self.index.ntotal} vectors, dim={dim}")

    def search(self, query_vec: np.ndarray, top_k: int = 20) -> tuple:
        """Returns (distances, indices)"""
        query_vec = query_vec.reshape(1, -1).astype(np.float32)
        distances, indices = self.index.search(query_vec, top_k)
        return distances[0], indices[0]


# ─────────────────────────────────────────────
# STAGE 6 — ADAPTIVE HYBRID RANKING
# ─────────────────────────────────────────────

class Stage6_HybridRanker:
    """
    Re-rank candidates bằng:
    Score(q,p) = α·S_semantic + β·S_gpu + γ·S_price + δ·S_battery + ε·S_portability

    Các trọng số thay đổi theo intent (từ Stage 3).
    """

    def rank(self, candidates_df: pd.DataFrame,
             semantic_scores: np.ndarray,
             ner: NERResult,
             sc: SemanticConstraints) -> pd.DataFrame:

        df = candidates_df.copy()
        df["s_semantic"] = semantic_scores

        # ── Filter cứng (hard constraints) ──────────────────
        if sc.require_discrete_gpu:
            df = df[df["has_discrete_gpu"] == True]

        if sc.require_high_refresh:
            df = df[df["refresh_rate"] >= 120]
        print("budget_min =", ner.budget_min)
        print("budget_max =", ner.budget_max)
        print("Min price in df =", df["price"].min())
        print("Max price in df =", df["price"].max())
        if ner.budget_max:
            df = df[df["price"] <= ner.budget_max * 1.05]  # +5% tolerance

        if ner.budget_min:
            df = df[df["price"] >= ner.budget_min * 0.95]

        if sc.min_ram > 0:
            df = df[df["ram_gb"] >= sc.min_ram]

        if sc.min_storage > 0:
            df = df[df["storage_gb"] >= sc.min_storage]

        if sc.max_weight_g < float('inf'):
            df = df[df["weight_g"] <= sc.max_weight_g * 1.1]

        if sc.min_battery_wh > 0:
            df = df[df["battery_wh"] >= sc.min_battery_wh * 0.9]

        if sc.preferred_brands and ner.brand:
            brand_mask = df["brand"].str.lower() == ner.brand.lower()
            if brand_mask.any():
                df = df[brand_mask]

        # if df.empty:
        #     # Nếu filter cứng loại hết → relax và lấy lại
        #     df = candidates_df.copy()
        #     df["s_semantic"] = semantic_scores
        if df.empty:
            df = candidates_df.copy()
            df["s_semantic"] = semantic_scores
            if ner.budget_max:
                df = df[
                    df["price"] <= ner.budget_max * 1.05
                ]

        # ── Normalize sub-scores ─────────────────────────────

        # S_price: cao hơn nếu giá phù hợp ngân sách
        max_price = df["price"].max() or 1
        if ner.budget_max:
            df["s_price"] = df["price"].apply(
                lambda p: 1 - abs(p - ner.budget_max) / (ner.budget_max + 1)
            )
        else:
            df["s_price"] = 1 - df["price"] / (max_price + 1)
        df["s_price"] = df["s_price"].clip(0, 1)

        # S_gpu: GPU rời = 1.0, tích hợp = 0.2
        df["s_gpu"] = df["has_discrete_gpu"].apply(lambda x: 1.0 if x else 0.2)

        # S_battery: normalize Wh
        max_bat = df["battery_wh"].max() or 1
        df["s_battery"] = (df["battery_wh"] / max_bat).clip(0, 1)

        # S_portability: nghịch đảo trọng lượng
        max_w = df["weight_g"].max() or 1
        df["s_portability"] = (1 - df["weight_g"] / max_w).clip(0, 1)

        # ── Adaptive weighted score ──────────────────────────
        w = sc.weights
        df["final_score"] = (
            w.get("alpha", 0.3)   * df["s_semantic"] +
            w.get("beta",  0.15)  * df["s_gpu"] +
            w.get("gamma", 0.25)  * df["s_price"] +
            w.get("delta", 0.15)  * df["s_battery"] +
            w.get("epsilon", 0.15) * df["s_portability"]
        )

        df = df.sort_values("final_score", ascending=False)
        return df
# ─────────────────────────────────────────────
# STAGE 7 — EXPLAINABLE RECOMMENDATION
# ─────────────────────────────────────────────

class Stage7_Explainer:
    """Giải thích tại sao laptop được gợi ý"""

    def explain(self, laptop: pd.Series, ner: NERResult,
                intent: IntentResult, sc: SemanticConstraints,
                rank: int) -> str:

        lines = []
        lines.append(f"\n{'='*60}")
        lines.append(f"  #{rank}. {laptop.get('name', 'N/A')}")
        lines.append(f"{'='*60}")

        # Giá
        price = laptop.get("price", 0)
        lines.append(f"  💰 Giá:       {price:,.0f} VND")

        # Specs
        lines.append(f"  🧠 CPU:        {laptop.get('cpu_name', 'N/A')}")
        lines.append(f"  💾 RAM:        {laptop.get('ram_gb', 0)} GB")
        lines.append(f"  💿 SSD:        {laptop.get('storage_gb', 0)} GB")
        lines.append(f"  🖥️  Màn hình:  {laptop.get('screen_res', 'N/A')} @ {laptop.get('refresh_rate', 60)} Hz")
        lines.append(f"  🔋 Pin:        {laptop.get('battery_wh', 0)} Wh")
        lines.append(f"  ⚖️  Trọng lượng: {laptop.get('weight_g', 0):.0f} g")
        gpu_val = laptop.get('gpu', 'N/A')
        lines.append(f"  🎮 GPU:        {gpu_val}")

        # Scores
        lines.append(f"\n  📊 Score Components:")
        lines.append(f"     Semantic similarity : {laptop.get('s_semantic', 0):.3f}")
        lines.append(f"     GPU score           : {laptop.get('s_gpu', 0):.3f}")
        lines.append(f"     Price score         : {laptop.get('s_price', 0):.3f}")
        lines.append(f"     Battery score       : {laptop.get('s_battery', 0):.3f}")
        lines.append(f"     Portability score   : {laptop.get('s_portability', 0):.3f}")
        lines.append(f"     ★ Final score       : {laptop.get('final_score', 0):.4f}")

        # Lý do gợi ý
        reasons = self._build_reasons(laptop, ner, intent, sc)
        lines.append(f"\n  ✅ Lý do gợi ý:")
        for r in reasons:
            lines.append(f"     • {r}")

        return "\n".join(lines)

    def _build_reasons(self, laptop, ner, intent, sc) -> list[str]:
        reasons = []
        primary = intent.primary

        if primary == "gaming":
            if laptop.get("has_discrete_gpu"):
                reasons.append("Có GPU rời — phù hợp gaming")
            if laptop.get("refresh_rate", 60) >= 120:
                reasons.append(f"Màn hình {laptop.get('refresh_rate')}Hz — mượt mà khi chơi game")

        elif primary == "office":
            if laptop.get("battery_wh", 0) >= 50:
                reasons.append(f"Pin {laptop.get('battery_wh')}Wh — đủ dùng cả ngày")
            if laptop.get("weight_g", 9999) <= 1800:
                reasons.append("Nhẹ, dễ mang theo")

        elif primary == "student":
            reasons.append("Cân bằng giữa giá và hiệu năng cho sinh viên")
            if laptop.get("battery_wh", 0) >= 40:
                reasons.append("Pin tốt, phù hợp học cả ngày")

        elif primary == "design":
            if laptop.get("has_discrete_gpu"):
                reasons.append("GPU rời hỗ trợ render và đồ họa")
            if laptop.get("ram_gb", 0) >= 16:
                reasons.append(f"RAM {laptop.get('ram_gb')}GB đủ dùng cho phần mềm thiết kế")

        elif primary == "programming":
            if laptop.get("ram_gb", 0) >= 16:
                reasons.append(f"RAM {laptop.get('ram_gb')}GB phù hợp chạy nhiều IDE và container")

        # Budget fit
        if ner.budget_max and laptop.get("price", 0) <= ner.budget_max:
            reasons.append(f"Trong ngân sách {ner.budget_max:,.0f} VND")

        # High semantic similarity
        if laptop.get("s_semantic", 0) >= 0.6:
            reasons.append("Mô tả sản phẩm khớp tốt với yêu cầu")

        if not reasons:
            reasons.append("Phù hợp nhất với yêu cầu tổng thể của bạn")

        return reasons

evaluation_queries = [
    {
        "query": "laptop gaming RTX 4060",
        "relevant_skus": ["ASUS123", "MSI999"]
    },
    {
        "query": "laptop sinh viên pin trâu",
        "relevant_skus": ["DELL111", "HP222"]
    }
]
# ─────────────────────────────────────────────
# STAGE — TF-IDF KEYWORD RETRIEVAL
# ─────────────────────────────────────────────

class Stage_KeywordTFIDF:

    def __init__(self, texts):

        self.vectorizer = TfidfVectorizer()

        self.doc_vectors = self.vectorizer.fit_transform(texts)

    def search(self, query, top_k=20):

        query_vec = self.vectorizer.transform([query])

        scores = cosine_similarity(
            query_vec,
            self.doc_vectors
        )[0]

        indices = np.argsort(scores)[::-1][:top_k]

        return scores[indices], indices
def semantic_search(self, query, top_k=10):

    preprocessed = self.stage1.process(query)

    query_vec = self.stage4.encode_query(
        preprocessed["normalized"]
    )

    distances, indices = self.stage5.search(
        query_vec,
        top_k
    )

    results = []

    for score, idx in zip(distances, indices):

        row = self.df.iloc[idx]

        results.append({
            "sku": row["sku"],
            "name": row["name"],
            "score": float(score)
        })

    return results
def keyword_search(self, query, top_k=10):

    scores, indices = self.keyword_stage.search(
        query,
        top_k
    )

    results = []

    for score, idx in zip(scores, indices):

        row = self.df.iloc[idx]

        results.append({
            "sku": row["sku"],
            "name": row["name"],
            "score": float(score)
        })

    return results
def hybrid_search(self, query, top_k=10):

    results = self.recommend(query)

    return [
        {
            "sku": r["sku"],
            "name": r["name"],
            "score": r["final_score"]
        }
        for r in results
    ]

# ─────────────────────────────────────────────
# FULL PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────

class LaptopRecommender:
    """Orchestrate toàn bộ 7-stage pipeline"""

    def __init__(self, csv_path: str, top_k: int = 5):
        self.top_k = top_k

        # Load data
        print("\n[Data] Loading dataset...")
        loader = LaptopDataLoader()
        self.df = loader.load(csv_path)
        print(f"[Data] Loaded {len(self.df)} laptops")

        # Build embeddings + FAISS index
        self.stage4 = Stage4_Embedder()
        print("[Stage 4] Encoding laptop corpus...")
        texts = self.df["text_repr"].tolist()
        embeddings = self.stage4.encode(texts)
        self.stage5 = Stage5_FAISS(embeddings)
        self.embeddings = embeddings
        self.keyword_stage = Stage_KeywordTFIDF(texts)

        # Init pipeline stages
        self.stage1 = Stage1_Preprocessor()
        self.stage2 = Stage2_NER_Intent()
        self.stage3 = Stage3_DomainReasoning()
        self.stage6 = Stage6_HybridRanker()
        self.stage7 = Stage7_Explainer()

        print("\n[Pipeline] Ready! ✓\n")

    def recommend(self, query: str) -> list[dict]:
        print(f"\n{'━'*60}")
        print(f"  QUERY: {query}")
        print(f"{'━'*60}")

        # ── Stage 1 ─────────────────────────────────────────
        preprocessed = self.stage1.process(query)
        print(f"\n[Stage 1] Tokens: {preprocessed['tokens'][:10]}...")

        # ── Stage 2 ─────────────────────────────────────────
        ner, intent = self.stage2.extract(preprocessed)
        print(f"\n[Stage 2] NER Result:")
        print("\n===== DEBUG BUDGET =====")
        print("budget_min =", ner.budget_min)
        print("budget_max =", ner.budget_max)
        print("========================")
        print(f"   RAM: {ner.ram_gb} GB | SSD: {ner.storage_gb} GB")
        print(f"   Brand: {ner.brand} | CPU: {ner.cpu_series} | GPU: {ner.gpu_keyword}")
        print(f"   Screen: {ner.screen_size}\" @ {ner.refresh_rate}Hz | Weight ≤ {ner.weight_max_g}g")
        print(f"\n[Stage 2] Intent: PRIMARY={intent.primary} | Secondary={intent.secondary}")
        print(f"   price_sensitive={intent.price_sensitive} | "
              f"perf={intent.performance_focused} | "
              f"portable={intent.portability_focused} | "
              f"battery={intent.battery_focused}")

        # ── Stage 3 ─────────────────────────────────────────
        sc = self.stage3.reason(ner, intent)
        print(f"\n[Stage 3] Semantic Constraints:")
        print(f"   min_RAM={sc.min_ram}GB | min_SSD={sc.min_storage}GB")
        print(f"   discrete_gpu={sc.require_discrete_gpu} | high_refresh={sc.require_high_refresh}")
        print(f"   max_weight={sc.max_weight_g}g | min_battery={sc.min_battery_wh}Wh")
        print(f"   Weights: {json.dumps({k: round(v,3) for k,v in sc.weights.items()})}")

        # ── Stage 4 ─────────────────────────────────────────
        query_vec = self.stage4.encode_query(preprocessed["normalized"])

        # ── Stage 5 ─────────────────────────────────────────
        retrieval_k = min(50, len(self.df))
        distances, indices = self.stage5.search(query_vec, top_k=retrieval_k)
        print(f"\n[Stage 5] Retrieved {len(indices)} candidates via FAISS")

        # Lấy candidates
        valid_indices = [i for i in indices if i < len(self.df)]
        candidates = self.df.iloc[valid_indices].copy()
        sem_scores = distances[:len(valid_indices)]

        # ── Stage 6 ─────────────────────────────────────────
        ranked = self.stage6.rank(candidates, sem_scores, ner, sc)
        if ranked.empty:
            print("Không tìm thấy laptop phù hợp ngân sách.")
            return []
        top_results = ranked.head(self.top_k)
        print(f"[Stage 6] Re-ranked, top {self.top_k} selected")

        # ── Stage 7 ─────────────────────────────────────────
        print(f"\n[Stage 7] RECOMMENDATIONS:")
        results = []
        for rank_idx, (_, row) in enumerate(top_results.iterrows(), 1):
            explanation = self.stage7.explain(row, ner, intent, sc, rank_idx)
            print(explanation)
            results.append({
                "rank": rank_idx,
                "sku": row.get("sku", ""),
                "name": row.get("name", ""),
                "price": row.get("price", 0),
                "final_score": row.get("final_score", 0),
                "explanation": explanation,
            })

        return results
    
    def semantic_search(self, query, top_k=10):

        preprocessed = self.stage1.process(query)

        query_vec = self.stage4.encode_query(
            preprocessed["normalized"]
        )

        distances, indices = self.stage5.search(
            query_vec,
            top_k
        )
        distances = distances.flatten()
        indices = indices.flatten()
        results = []

        for score, idx in zip(distances, indices):

            row = self.df.iloc[idx]

            results.append({
                "sku": row["sku"],
                "name": row["name"],
                "score": float(score)
            })

        return results
    def hybrid_search(self, query, top_k=10):

        results = self.recommend(query)

        return [
            {
                "sku": r["sku"],
                "name": r["name"],
                "score": float(r["final_score"])
            }
            for r in results[:top_k]
        ]


    # ============================================================
    # TF-IDF SEARCH
    # ============================================================

    def keyword_search(self, query, top_k=10):

        scores, indices = self.keyword_stage.search(
            query,
            top_k
        )
        results = []

        for score, idx in zip(scores, indices):

            row = self.df.iloc[idx]

            results.append({
                "sku": row["sku"],
                "name": row["name"],
                "score": float(score)
            })

        return results
    
class Stage_KeywordMatcher:

    def score(self, query_tokens, text_repr):

        text = text_repr.lower()

        matched = 0

        for token in query_tokens:
            if token.lower() in text:
                matched += 1

        return matched / max(len(query_tokens), 1)
    # ============================================================
    # SEMANTIC SEARCH
    # ============================================================

    # def semantic_search(self, query, top_k=10):

    #     preprocessed = self.stage1.process(query)

    #     query_vec = self.stage4.encode_query(
    #         preprocessed["normalized"]
    #     )

    #     distances, indices = self.stage5.search(
    #         query_vec,
    #         top_k
    #     )

    #     results = []

    #     for score, idx in zip(distances, indices):

    #         row = self.df.iloc[idx]

    #         results.append({
    #             "sku": row["sku"],
    #             "name": row["name"],
    #             "score": float(score)
    #         })

    #     return results

    # ============================================================
    # TF-IDF SEARCH
    # ============================================================

    def keyword_search(self, query, top_k=10):

        scores, indices = self.keyword_stage.search(
            query,
            top_k
        )

        results = []

        for score, idx in zip(scores, indices):

            row = self.df.iloc[idx]

            results.append({
                "sku": row["sku"],
                "name": row["name"],
                "score": float(score)
            })

        return results

    # ============================================================
    # HYBRID SEARCH
    # ============================================================

    # def hybrid_search(self, query, top_k=10):

    #     results = self.recommend(query)

    #     return [
    #         {
    #             "sku": ['sku'],
    #             "name": ['name'],
    #             "score": ['final_score']
    #         }
    #     ]

# ─────────────────────────────────────────────
# DEMO / MAIN
# ─────────────────────────────────────────────

def main():
    import sys

    # Đường dẫn CSV — thay bằng path thực tế của bạn
    CSV_PATH = "data/dataset.xlsx"

    if len(sys.argv) > 1:
        CSV_PATH = sys.argv[1]

    try:
        recommender = LaptopRecommender(CSV_PATH, top_k=5)
    except FileNotFoundError:
        print(f"\n[ERROR] Không tìm thấy file: {CSV_PATH}")
        print("Chạy: python laptop_nlp_pipeline.py <path_to_csv>")
        print("\n--- DEMO với dữ liệu giả ---")
        return

    # Interactive loop
    print("\n" + "="*60)
    print("  LAPTOP RECOMMENDATION SYSTEM — NLP PIPELINE")
    print("  Nhập câu hỏi để tìm laptop phù hợp (q để thoát)")
    print("="*60)

    test_queries = [
        "lLaptop dưới 15 triệu",
        "Laptop khoảng 30 triệu",
        "Laptop trên 50 triệu",
        "Laptop dưới 15 triệu"
    ]

    print("\n[Demo Queries]")
    for i, q in enumerate(test_queries, 1):
        print(f"  {i}. {q}")

    print("\n" + "="*60)
    print("  SEARCH METHOD COMPARISON")
    print("="*60)

    compare_queries = [
           "lLaptop dưới 15 triệu",
            "Laptop khoảng 30 triệu",
            "Laptop trên 50 triệu",
            "Laptop dưới 15 triệu"
    ]

    for compare_query in compare_queries:

        print("\n" + "#"*80)
        print(f"QUERY: {compare_query}")
        print("#"*80)

        # ─────────────────────────────────────
        # 1. SEMANTIC SEARCH
        # ─────────────────────────────────────

        print("\n[1] SEMANTIC SEARCH")

        semantic_results = recommender.semantic_search(
            compare_query,
            top_k=5
        )

        for i, item in enumerate(semantic_results, 1):

            print(f"\n#{i}")
            print(f"SKU   : {item['sku']}")
            print(f"NAME  : {item['name']}")
            print(f"SCORE : {round(item['score'], 4)}")

        # ─────────────────────────────────────
        # 2. TF-IDF SEARCH
        # ─────────────────────────────────────

        print("\n[2] TF-IDF SEARCH")

        keyword_results = recommender.keyword_search(
            compare_query,
            top_k=5
        )

        for i, item in enumerate(keyword_results, 1):

            print(f"\n#{i}")
            print(f"SKU   : {item['sku']}")
            print(f"NAME  : {item['name']}")
            print(f"SCORE : {round(item['score'], 4)}")

        # ─────────────────────────────────────
        # 3. HYBRID SEARCH
        # ─────────────────────────────────────

        print("\n[3] HYBRID SEARCH")

        hybrid_results = recommender.hybrid_search(
            compare_query,
            top_k=5
        )

        for i, item in enumerate(hybrid_results, 1):

            print(f"\n#{i}")
            print(f"SKU   : {item['sku']}")
            print(f"NAME  : {item['name']}")
            print(f"SCORE : {round(item['score'], 4)}")

        # ─────────────────────────────────────
        # OVERLAP ANALYSIS
        # ─────────────────────────────────────

        semantic_skus = set(
            [x["sku"] for x in semantic_results]
        )

        keyword_skus = set(
            [x["sku"] for x in keyword_results]
        )

        hybrid_skus = set(
            [x["sku"] for x in hybrid_results]
        )

        print("\n" + "-"*60)
        print("OVERLAP ANALYSIS")
        print("-"*60)

        print(
            f"Semantic ∩ TF-IDF : "
            f"{len(semantic_skus & keyword_skus)}"
        )

        print(
            f"Semantic ∩ Hybrid : "
            f"{len(semantic_skus & hybrid_skus)}"
        )

        print(
            f"TF-IDF ∩ Hybrid : "
            f"{len(keyword_skus & hybrid_skus)}"
        )
    while True:
        print("\n" + "-"*60)
        user_input = input("Nhập query (hoặc số 1-5 để dùng demo query, q để thoát): ").strip()

        if user_input.lower() in ("q", "quit", "exit"):
            print("Goodbye!")
            break

        if user_input.isdigit() and 1 <= int(user_input) <= len(test_queries):
            query = test_queries[int(user_input) - 1]
        else:
            query = user_input

        if not query:
            continue

        recommender.recommend(query)
if __name__ == "__main__":
    main()