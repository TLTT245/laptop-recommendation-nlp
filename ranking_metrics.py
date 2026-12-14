import math
import numpy as np
import pandas as pd


# =====================================================
# PRECISION@K
# =====================================================

def precision_at_k(recommended, relevant, k=5):

    recommended_k = recommended[:k]

    hit_count = len(
        set(recommended_k) & set(relevant)
    )

    return hit_count / k


# =====================================================
# RECALL@K
# =====================================================

def recall_at_k(recommended, relevant, k=5):

    recommended_k = recommended[:k]

    hit_count = len(
        set(recommended_k) & set(relevant)
    )

    if len(relevant) == 0:
        return 0

    return hit_count / len(relevant)


# =====================================================
# HIT RATE@K
# =====================================================

def hit_rate_at_k(recommended, relevant, k=5):

    recommended_k = recommended[:k]

    for item in recommended_k:

        if item in relevant:
            return 1

    return 0


# =====================================================
# MRR
# =====================================================

def reciprocal_rank(recommended, relevant):

    for idx, item in enumerate(recommended):

        if item in relevant:
            return 1 / (idx + 1)

    return 0


# =====================================================
# DCG
# =====================================================

def dcg_at_k(recommended, relevant, k=5):

    dcg = 0

    for i, item in enumerate(recommended[:k]):

        if item in relevant:

            dcg += 1 / math.log2(i + 2)

    return dcg


# =====================================================
# NDCG
# =====================================================

def ndcg_at_k(recommended, relevant, k=5):

    dcg = dcg_at_k(
        recommended,
        relevant,
        k
    )

    ideal_recommended = relevant[:k]

    idcg = dcg_at_k(
        ideal_recommended,
        relevant,
        k
    )

    if idcg == 0:
        return 0

    return dcg / idcg


# =====================================================
# FULL EVALUATION
# =====================================================

def evaluate_system(
    recommendation_system,
    evaluation_dataset,
    k=5
):

    precision_scores = []
    recall_scores = []
    hit_scores = []
    ndcg_scores = []
    mrr_scores = []

    print("\n===================================")
    print("EVALUATION START")
    print("===================================\n")

    for sample in evaluation_dataset:

        query = sample["query"]

        relevant = sample["relevant"]

        print(f"\nQuery: {query}")

        # ==========================================
        # GET RECOMMENDATIONS
        # ==========================================

        results = recommendation_system.recommend(
            query=query,
            top_n=k
        )

        recommended = [
            r["sku"]
            for r in results
        ]

        print("Recommended:", recommended)
        print("Relevant:", relevant)

        # ==========================================
        # METRICS
        # ==========================================

        p = precision_at_k(
            recommended,
            relevant,
            k
        )

        r = recall_at_k(
            recommended,
            relevant,
            k
        )

        h = hit_rate_at_k(
            recommended,
            relevant,
            k
        )

        n = ndcg_at_k(
            recommended,
            relevant,
            k
        )

        m = reciprocal_rank(
            recommended,
            relevant
        )

        precision_scores.append(p)
        recall_scores.append(r)
        hit_scores.append(h)
        ndcg_scores.append(n)
        mrr_scores.append(m)

        print(f"Precision@{k}: {p:.4f}")
        print(f"Recall@{k}: {r:.4f}")
        print(f"NDCG@{k}: {n:.4f}")
        print(f"HitRate@{k}: {h:.4f}")
        print(f"MRR: {m:.4f}")

    # ==========================================
    # FINAL RESULT
    # ==========================================

    final_metrics = {

        f"Precision@{k}":
            np.mean(precision_scores),

        f"Recall@{k}":
            np.mean(recall_scores),

        f"NDCG@{k}":
            np.mean(ndcg_scores),

        f"HitRate@{k}":
            np.mean(hit_scores),

        "MRR":
            np.mean(mrr_scores)
    }

    print("\n===================================")
    print("FINAL RESULT")
    print("===================================\n")

    for key, value in final_metrics.items():

        print(f"{key}: {value:.4f}")

    return final_metrics