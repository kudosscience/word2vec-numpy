from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Tuple
import urllib.request
import zipfile

import numpy as np

TEXT8_URL = "http://mattmahoney.net/dc/text8.zip"
TEXT8_ZIP_NAME = "text8.zip"
TEXT8_TXT_NAME = "text8"
UNKNOWN_TOKEN = "<UNK>"


@dataclass
class Vocabulary:
    word_to_id: dict[str, int]
    id_to_word: list[str]
    counts: np.ndarray
    total_tokens: int


def download_text8_excerpt(
    data_dir: str | Path,
    excerpt_tokens: int,
    force: bool = False,
) -> Path:
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    zip_path = data_path / TEXT8_ZIP_NAME
    full_text_path = data_path / TEXT8_TXT_NAME
    excerpt_path = data_path / f"text8_excerpt_{excerpt_tokens}.txt"

    if force and excerpt_path.exists():
        excerpt_path.unlink()

    if not zip_path.exists():
        urllib.request.urlretrieve(TEXT8_URL, zip_path)

    if not full_text_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extract(TEXT8_TXT_NAME, data_path)

    if excerpt_path.exists():
        return excerpt_path

    with open(full_text_path, "r", encoding="utf-8") as file:
        tokens = file.read().split()

    excerpt = tokens[:excerpt_tokens]
    excerpt_text = " ".join(excerpt)
    with open(excerpt_path, "w", encoding="utf-8") as file:
        file.write(excerpt_text)

    return excerpt_path


def tokenize_file(file_path: str | Path, max_tokens: int | None = None) -> list[str]:
    with open(file_path, "r", encoding="utf-8") as file:
        tokens = file.read().split()

    if max_tokens is not None:
        return tokens[:max_tokens]

    return tokens


def build_vocabulary(
    tokens: list[str],
    min_count: int,
    max_vocab_size: int | None,
) -> Vocabulary:
    counts = Counter(tokens)

    filtered = [(word, count) for word, count in counts.items() if count >= min_count]
    filtered.sort(key=lambda item: (-item[1], item[0]))

    if max_vocab_size is not None:
        max_words = max(max_vocab_size - 1, 0)
        filtered = filtered[:max_words]

    id_to_word = [UNKNOWN_TOKEN]
    word_counts = []

    kept_words = set()
    for word, count in filtered:
        id_to_word.append(word)
        word_counts.append(count)
        kept_words.add(word)

    unknown_count = sum(count for word, count in counts.items() if word not in kept_words)
    all_counts = np.array([unknown_count] + word_counts, dtype=np.int64)

    word_to_id = {word: index for index, word in enumerate(id_to_word)}
    return Vocabulary(
        word_to_id=word_to_id,
        id_to_word=id_to_word,
        counts=all_counts,
        total_tokens=len(tokens),
    )


def encode_tokens(tokens: list[str], vocabulary: Vocabulary) -> np.ndarray:
    unknown_id = vocabulary.word_to_id[UNKNOWN_TOKEN]
    encoded = [vocabulary.word_to_id.get(token, unknown_id) for token in tokens]
    return np.array(encoded, dtype=np.int32)


def compute_discard_probabilities(
    counts: np.ndarray,
    total_tokens: int,
    threshold: float,
) -> np.ndarray:
    frequencies = counts / float(total_tokens)
    frequencies = np.maximum(frequencies, 1e-12)
    discard = 1.0 - np.sqrt(threshold / frequencies)
    discard = np.clip(discard, 0.0, 1.0)
    return discard.astype(np.float32)


def subsample_encoded_tokens(
    encoded_tokens: np.ndarray,
    discard_probabilities: np.ndarray,
    random_state: np.random.Generator,
) -> np.ndarray:
    token_discard_probs = discard_probabilities[encoded_tokens]
    random_values = random_state.random(encoded_tokens.shape[0])
    keep_mask = random_values > token_discard_probs
    return encoded_tokens[keep_mask]


def build_skipgram_pairs(encoded_tokens: np.ndarray, window_size: int) -> Tuple[np.ndarray, np.ndarray]:
    centers_list = []
    contexts_list = []

    for offset in range(1, window_size + 1):
        centers_forward = encoded_tokens[offset:]
        contexts_forward = encoded_tokens[:-offset]

        centers_backward = encoded_tokens[:-offset]
        contexts_backward = encoded_tokens[offset:]

        centers_list.append(centers_forward)
        contexts_list.append(contexts_forward)
        centers_list.append(centers_backward)
        contexts_list.append(contexts_backward)

    centers = np.concatenate(centers_list).astype(np.int32)
    contexts = np.concatenate(contexts_list).astype(np.int32)
    return centers, contexts


class NegativeSampler:
    def __init__(self, counts: np.ndarray, power: float, seed: int) -> None:
        adjusted = np.power(counts.astype(np.float64), power)
        adjusted_sum = adjusted.sum()
        self.probabilities = adjusted / adjusted_sum
        self.vocab_size = counts.shape[0]
        self.random_state = np.random.default_rng(seed)

    def sample(
        self,
        batch_size: int,
        num_negatives: int,
        positive_contexts: np.ndarray | None = None,
    ) -> np.ndarray:
        negatives = self.random_state.choice(
            self.vocab_size,
            size=(batch_size, num_negatives),
            p=self.probabilities,
        )

        if positive_contexts is None:
            return negatives.astype(np.int32)

        positive_contexts = positive_contexts.reshape(-1, 1)
        collision_mask = negatives == positive_contexts

        while np.any(collision_mask):
            replacement_values = self.random_state.choice(
                self.vocab_size,
                size=int(collision_mask.sum()),
                p=self.probabilities,
            )
            negatives[collision_mask] = replacement_values
            collision_mask = negatives == positive_contexts

        return negatives.astype(np.int32)


def batch_iterator(
    centers: np.ndarray,
    contexts: np.ndarray,
    batch_size: int,
    shuffle: bool,
    random_state: np.random.Generator,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    num_examples = centers.shape[0]
    indices = np.arange(num_examples)

    if shuffle:
        random_state.shuffle(indices)

    for start in range(0, num_examples, batch_size):
        end = start + batch_size
        batch_indices = indices[start:end]
        yield centers[batch_indices], contexts[batch_indices]
