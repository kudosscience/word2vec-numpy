from __future__ import annotations

import argparse

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nearest-neighbor lookup for trained SGNS embeddings")
    parser.add_argument("--model", type=str, default="artifacts/word2vec_sgns.npz")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def cosine_similarity_search(
    embeddings: np.ndarray,
    query_index: int,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    normalized = embeddings / norms

    query_vector = normalized[query_index]
    scores = normalized @ query_vector
    scores[query_index] = -np.inf

    top_indices = np.argpartition(-scores, top_k)[:top_k]
    top_indices = top_indices[np.argsort(-scores[top_indices])]
    top_scores = scores[top_indices]

    return top_indices, top_scores


def main() -> None:
    args = parse_args()

    data = np.load(args.model, allow_pickle=True)
    embeddings = data["W_in"]
    id_to_word = data["id_to_word"].tolist()
    word_to_id = {word: index for index, word in enumerate(id_to_word)}

    if args.query not in word_to_id:
        print(f"Word '{args.query}' not in vocabulary.")
        return

    query_id = word_to_id[args.query]
    nearest_ids, nearest_scores = cosine_similarity_search(
        embeddings=embeddings,
        query_index=query_id,
        top_k=args.top_k,
    )

    print(f"Query: {args.query}")
    for rank, (word_id, score) in enumerate(zip(nearest_ids, nearest_scores), start=1):
        print(f"{rank:2d}. {id_to_word[word_id]}\t{score:.4f}")


if __name__ == "__main__":
    main()
