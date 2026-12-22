
from typing import List, Dict


def reciprocal_rank_fusion(
    *ranked_lists: List[Dict],
    k: int = 60,
    top_k: int = 5
) -> List[Dict]:

    fused_results = {}

    for ranked_list in ranked_lists:

        for rank, result in enumerate(ranked_list, start=1):

            # Unique identifier for each chunk
            chunk_key = (
                result["source"],
                result["page"],
                result["chunk_id"]
            )

            if chunk_key not in fused_results:

                fused_results[chunk_key] = {
                    "text": result["text"],
                    "source": result["source"],
                    "page": result["page"],
                    "chunk_id": result["chunk_id"],
                    "rrf_score": 0.0,
                    "retrieval_ranks": []
                }

            # Calculate RRF score
            fused_results[chunk_key]["rrf_score"] += (
                1 / (k + rank)
            )

            fused_results[chunk_key]["retrieval_ranks"].append(rank)

    # Sort by combined RRF score
    final_results = sorted(
        fused_results.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    return final_results[:top_k]
