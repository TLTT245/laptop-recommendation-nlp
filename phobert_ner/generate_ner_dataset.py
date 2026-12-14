import re

# ==========================================
# LOAD GENERATED QUERIES
# ==========================================

with open(
    "synthetic_queries.txt",
    "r",
    encoding="utf-8"
) as f:

    queries = f.readlines()

queries = [q.strip() for q in queries]

# ==========================================
# ENTITY KEYWORDS
# ==========================================

USECASE_WORDS = [
    "AI",
    "gaming",
    "văn phòng",
    "machine learning",
    "deep learning"
]

GPU_WORDS = [
    "RTX2050",
    "RTX3050",
    "RTX4050",
    "RTX4060",
    "RTX4070"
]

CPU_WORDS = [
    "i3",
    "i5",
    "i7",
    "i9",
    "Ryzen",
    "Ryzen 5",
    "Ryzen 7",
    "Ryzen 9"
]

BRANDS = [
    "ASUS",
    "Acer",
    "Dell",
    "HP",
    "Lenovo",
    "MSI",
    "Apple"
]

# ==========================================
# TOKEN LABEL FUNCTION
# ==========================================

def label_token(token):

    token_lower = token.lower()

    # ======================================
    # PRODUCT
    # ======================================

    if token_lower == "laptop":
        return "B-PRODUCT"

    # ======================================
    # USE CASE
    # ======================================

    for word in USECASE_WORDS:

        if token_lower == word.lower():

            return "B-USECASE"

    # ======================================
    # GPU
    # ======================================

    for gpu in GPU_WORDS:

        if token.upper() == gpu.upper():

            return "B-GPU"

    # ======================================
    # CPU
    # ======================================

    for cpu in CPU_WORDS:

        if token_lower == cpu.lower():

            return "B-CPU"

    # ======================================
    # BRAND
    # ======================================

    for brand in BRANDS:

        if token_lower == brand.lower():

            return "B-BRAND"

    # ======================================
    # RAM
    # ======================================

    if re.match(r'\d+GB', token.upper()):

        return "B-RAM"

    # ======================================
    # SSD
    # ======================================

    if "SSD" in token.upper():

        return "B-SSD"

    # ======================================
    # BUDGET
    # ======================================

    if token.isdigit():

        return "B-BUDGET"

    if token_lower == "triệu":

        return "I-BUDGET"

    # ======================================
    # O
    # ======================================

    return "O"

# ==========================================
# CREATE NER DATASET
# ==========================================

ner_lines = []

for query in queries:

    tokens = query.split()

    for token in tokens:

        label = label_token(token)

        ner_lines.append(
            f"{token}\t{label}"
        )

    # sentence separator
    ner_lines.append("")

# ==========================================
# SAVE FILE
# ==========================================

with open(
    "ner_dataset.txt",
    "w",
    encoding="utf-8"
) as f:

    for line in ner_lines:

        f.write(line + "\n")

# ==========================================
# DONE
# ==========================================

print("\nNER dataset generated successfully!")

print("\n===== SAMPLE =====\n")

for line in ner_lines[:50]:

    print(line)