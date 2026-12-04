"""Reciprocal Rank Fusion (RRF)."""

from typing import List, Dict

def rrf(result_lists: list[list[dict]], k: int = 60, key: str = "id") -> list[dict]:
    """Combine multiple ranked result lists using Reciprocal Rank Fusion."""

    scores: dict[str, float] = {}
    items: dict[str, dict] = {}

    # Iterate through each retrieval result list (vector search, keyword search, etc.)
    for results in result_lists:

        # Enumerate gives each chunk its position (rank), starting from 1
        for rank, item in enumerate(results, start=1):

            # Calculate RRF score: 1 / (k + rank)
            # If a chunk appears in multiple lists, add its scores together
            scores[item[key]] = scores.get(item[key], 0.0) + 1.0 / (k + rank)

            # Store the original chunk using its ID for later retrieval
            items[item[key]] = item

    # Sort chunk IDs by RRF score (highest first)
    # Return the original chunk objects in the new ranked order
    return [
        items[i]
        for i in sorted(scores, key=scores.get, reverse=True)
    ]
