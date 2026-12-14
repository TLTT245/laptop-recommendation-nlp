import requests
from bs4 import BeautifulSoup
import json
import re
import uuid

BASE_URL = "https://fptshop.com.vn/may-tinh-xach-tay"

headers = {
    "User-Agent": "Mozilla/5.0"
}

# ========================
# ✅ FIX SELECTOR
# ========================

SELECTORS = {
    # 🔥 dùng href pattern (ổn định nhất)
    "product_link": 'a[href*="/may-tinh-xach-tay/"]',

    "name": "h1",

    # ❗ FIX: id phải dùng #
    "price": "#product_price"
}

# ========================
# CLEAN FUNCTIONS
# ========================

def clean_price(text):
    return int(re.sub(r"[^\d]", "", text)) if text else 0

def extract_number(text):
    if not text:
        return None
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else None

def extract_cpu(text):
    text = text.lower()
    if "i7" in text:
        return "i7"
    elif "i5" in text:
        return "i5"
    elif "i3" in text:
        return "i3"
    elif "ryzen 7" in text:
        return "ryzen7"
    elif "ryzen 5" in text:
        return "ryzen5"
    return "unknown"

# ========================
# GET PRODUCT LINKS
# ========================

def get_product_links():
    res = requests.get(BASE_URL, headers=headers)
    soup = BeautifulSoup(res.text, "html.parser")

    links = []

    for a in soup.select(SELECTORS["product_link"]):
        href = a.get("href")

        if href and "?" not in href:
            full_link = "https://fptshop.com.vn" + href

            if "/may-tinh-xach-tay/" in full_link:
                links.append(full_link)

    links = list(set(links))

    print("DEBUG LINKS:", links[:5])

    return links[:5]

# ========================
# PARSE PRODUCT
# ========================

def parse_product(url):
    res = requests.get(url, headers=headers)
    soup = BeautifulSoup(res.text, "html.parser")

    # NAME
    name_tag = soup.select_one(SELECTORS["name"])
    name = name_tag.text.strip() if name_tag else ""

    # PRICE
    price_tag = soup.select_one(SELECTORS["price"])
    price = clean_price(price_tag.text) if price_tag else 0

    # ========================
    # 🔥 PARSE TABLE SPEC (QUAN TRỌNG)
    # ========================

    specs = {}

    rows = soup.select("[id^='spec-item'] tr")  # 🔥 key selector

    for row in rows:
        cols = row.find_all(["td", "th"])
        if len(cols) >= 2:
            key = cols[0].text.strip().lower()
            value = cols[1].text.strip().lower()
            specs[key] = value

    print("DEBUG SPECS:", specs)

    # ========================
    # MAP DATA
    # ========================

    def get_spec(keys):
        for k in keys:
            if k in specs:
                return specs[k]
        return ""

    cpu_text = get_spec(["bộ vi xử lý", "cpu"])
    ram_text = get_spec(["ram"])
    storage_text = get_spec(["ổ cứng", "lưu trữ"])
    screen_text = get_spec(["màn hình"])

    product = {
        "id": str(uuid.uuid4()),
        "name": name,
        "brand": name.split()[1] if name else "",

        "price": price,

        "cpu": extract_cpu(cpu_text),
        "ram": extract_number(ram_text),
        "storage": extract_number(storage_text),

        "screen_size": extract_number(screen_text),

        "weight": None,
        "battery_hours": None,
        "warranty_months": None,

        "rating": None,
        "review_count": None,
        "sold": None
    }

    print("RESULT:", product)

    return product

# ========================
# MAIN
# ========================

def main():
    links = get_product_links()

    data = []

    for link in links:
        try:
            print("\nCrawling:", link)
            p = parse_product(link)
            data.append(p)
        except Exception as e:
            print("Error:", e)

    with open("products.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("\nDONE!")

if __name__ == "__main__":
    main()