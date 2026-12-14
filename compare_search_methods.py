# ============================================================
# FILE: compare_search_methods.py
# So sánh:
#   1. Semantic Search (SBERT + FAISS)
#   2. TF-IDF Keyword Search
#   3. Hybrid Search
#
# CHẠY:
#   python compare_search_methods.py
#
# NHỚ:
#   sửa DATASET_PATH bên dưới
# ============================================================

from recommender import LaptopRecommender
import pandas as pd
import time

# ============================================================
# CONFIG
# ============================================================

DATASET_PATH = "data/dataset.xlsx"

TOP_K = 5

# ============================================================
# TEST QUERIES
# ============================================================

TEST_QUERIES = [

    "laptop gaming RTX 4060 144Hz",

    "laptop sinh viên pin trâu nhẹ",

    "laptop văn phòng i5 dưới 15 triệu",

    "laptop đồ họa render Ryzen 7",

    "laptop lập trình 16GB RAM SSD 512GB"

]

# ============================================================
# HELPER
# ============================================================

def print_results(title, results):

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    if len(results) == 0:
        print("Không có kết quả")
        return

    for i, item in enumerate(results, 1):

        score = round(float(item["score"]), 4)

        print(f"\n#{i}")
        print(f"SKU   : {item['sku']}")
        print(f"NAME  : {item['name']}")
        print(f"SCORE : {score}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nLoading recommender system...\n")

    recommender = LaptopRecommender(
        DATASET_PATH,
        top_k=TOP_K
    )

    print("\nREADY!")
    print("=" * 80)

    for query in TEST_QUERIES:

        print("\n\n" + "#" * 80)
        print(f"QUERY: {query}")
        print("#" * 80)

        # ====================================================
        # 1. SEMANTIC SEARCH
        # ====================================================

        start = time.time()

        semantic_results = recommender.semantic_search(
            query,
            top_k=TOP_K
        )

        semantic_time = time.time() - start

        # ====================================================
        # 2. TF-IDF SEARCH
        # ====================================================

        start = time.time()

        keyword_results = recommender.keyword_search(
            query,
            top_k=TOP_K
        )

        keyword_time = time.time() - start

        # ====================================================
        # 3. HYBRID SEARCH
        # ====================================================

        start = time.time()

        hybrid_results = recommender.hybrid_search(
            query,
            top_k=TOP_K
        )

        hybrid_time = time.time() - start

        # ====================================================
        # PRINT RESULTS
        # ====================================================

        print_results(
            f"SEMANTIC SEARCH | Time = {semantic_time:.4f}s",
            semantic_results
        )

        print_results(
            f"TF-IDF SEARCH | Time = {keyword_time:.4f}s",
            keyword_results
        )

        print_results(
            f"HYBRID SEARCH | Time = {hybrid_time:.4f}s",
            hybrid_results
        )

        # ====================================================
        # OVERLAP ANALYSIS
        # ====================================================

        semantic_skus = set(
            [x["sku"] for x in semantic_results]
        )

        keyword_skus = set(
            [x["sku"] for x in keyword_results]
        )

        hybrid_skus = set(
            [x["sku"] for x in hybrid_results]
        )

        print("\n" + "-" * 80)
        print("OVERLAP ANALYSIS")
        print("-" * 80)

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

        # ====================================================
        # BEST METHOD
        # ====================================================

        print("\n" + "-" * 80)
        print("TOP-1 COMPARISON")
        print("-" * 80)

        if semantic_results:
            print(
                f"Semantic Top1 : "
                f"{semantic_results[0]['name']}"
            )

        if keyword_results:
            print(
                f"TF-IDF Top1   : "
                f"{keyword_results[0]['name']}"
            )

        if hybrid_results:
            print(
                f"Hybrid Top1   : "
                f"{hybrid_results[0]['name']}"
            )

    print("\n\nDONE!")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()