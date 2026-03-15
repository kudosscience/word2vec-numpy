from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dataset import (
    NegativeSampler,
    batch_iterator,
    build_skipgram_pairs,
    build_vocabulary,
    compute_discard_probabilities,
    download_text8_excerpt,
    encode_tokens,
    subsample_encoded_tokens,
    tokenize_file,
)
from word2vec import SGNSWord2Vec

DEFAULT_EXCERPT_TOKENS = 200_000
DEFAULT_EMBEDDING_DIM = 100
DEFAULT_WINDOW_SIZE = 2
DEFAULT_NUM_NEGATIVES = 5
DEFAULT_BATCH_SIZE = 256
DEFAULT_EPOCHS = 2
DEFAULT_MIN_COUNT = 5
DEFAULT_MAX_VOCAB = 30_000
DEFAULT_LR = 0.025
DEFAULT_MIN_LR_RATIO = 0.1
DEFAULT_SUBSAMPLE_T = 1e-5
DEFAULT_SEED = 42
DEFAULT_LOG_EVERY = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a vectorized NumPy SGNS word2vec model")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output", type=str, default="artifacts/word2vec_sgns.npz")
    parser.add_argument("--excerpt-tokens", type=int, default=DEFAULT_EXCERPT_TOKENS)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--num-negatives", type=int, default=DEFAULT_NUM_NEGATIVES)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--min-count", type=int, default=DEFAULT_MIN_COUNT)
    parser.add_argument("--max-vocab", type=int, default=DEFAULT_MAX_VOCAB)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--min-lr-ratio", type=float, default=DEFAULT_MIN_LR_RATIO)
    parser.add_argument("--subsample-t", type=float, default=DEFAULT_SUBSAMPLE_T)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--log-every", type=int, default=DEFAULT_LOG_EVERY)
    return parser.parse_args()


def linear_decay(initial_lr: float, min_lr_ratio: float, step: int, total_steps: int) -> float:
    if total_steps <= 1:
        return initial_lr

    progress = step / float(total_steps - 1)
    min_lr = initial_lr * min_lr_ratio
    return initial_lr - (initial_lr - min_lr) * progress


def main() -> None:
    args = parse_args()

    rng = np.random.default_rng(args.seed)

    print("Downloading/loading text8 excerpt...")
    excerpt_path = download_text8_excerpt(
        data_dir=args.data_dir,
        excerpt_tokens=args.excerpt_tokens,
    )

    print("Tokenizing...")
    tokens = tokenize_file(excerpt_path)

    print("Building vocabulary...")
    vocabulary = build_vocabulary(
        tokens=tokens,
        min_count=args.min_count,
        max_vocab_size=args.max_vocab,
    )

    encoded_tokens = encode_tokens(tokens, vocabulary)

    discard_probabilities = compute_discard_probabilities(
        counts=vocabulary.counts,
        total_tokens=vocabulary.total_tokens,
        threshold=args.subsample_t,
    )

    encoded_tokens = subsample_encoded_tokens(
        encoded_tokens=encoded_tokens,
        discard_probabilities=discard_probabilities,
        random_state=rng,
    )

    print("Building skip-gram pairs...")
    centers, contexts = build_skipgram_pairs(
        encoded_tokens=encoded_tokens,
        window_size=args.window_size,
    )

    print(f"Vocabulary size: {len(vocabulary.id_to_word):,}")
    print(f"Training pairs: {centers.shape[0]:,}")

    negative_sampler = NegativeSampler(
        counts=vocabulary.counts,
        power=0.75,
        seed=args.seed,
    )

    model = SGNSWord2Vec(
        vocab_size=len(vocabulary.id_to_word),
        embedding_dim=args.embedding_dim,
        seed=args.seed,
    )

    steps_per_epoch = (centers.shape[0] + args.batch_size - 1) // args.batch_size
    total_steps = max(1, args.epochs * steps_per_epoch)

    global_step = 0

    for epoch in range(args.epochs):
        running_loss = 0.0

        iterator = batch_iterator(
            centers=centers,
            contexts=contexts,
            batch_size=args.batch_size,
            shuffle=True,
            random_state=rng,
        )

        for batch_index, (center_batch, context_batch) in enumerate(iterator, start=1):
            negative_batch = negative_sampler.sample(
                batch_size=center_batch.shape[0],
                num_negatives=args.num_negatives,
                positive_contexts=context_batch,
            )

            lr = linear_decay(
                initial_lr=args.lr,
                min_lr_ratio=args.min_lr_ratio,
                step=global_step,
                total_steps=total_steps,
            )

            batch_loss = model.train_batch(
                centers=center_batch,
                contexts=context_batch,
                negatives=negative_batch,
                learning_rate=lr,
            )

            running_loss += batch_loss
            global_step += 1

            if batch_index % args.log_every == 0:
                average_loss = running_loss / args.log_every
                print(
                    f"epoch={epoch + 1} step={batch_index}/{steps_per_epoch} "
                    f"lr={lr:.5f} avg_loss={average_loss:.4f}"
                )
                running_loss = 0.0

        if running_loss > 0.0:
            remainder = steps_per_epoch % args.log_every
            divisor = remainder if remainder != 0 else args.log_every
            average_loss = running_loss / divisor
            print(
                f"epoch={epoch + 1} step={steps_per_epoch}/{steps_per_epoch} "
                f"lr={lr:.5f} avg_loss={average_loss:.4f}"
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        W_in=model.W_in,
        W_out=model.W_out,
        id_to_word=np.array(vocabulary.id_to_word, dtype=object),
        counts=vocabulary.counts,
    )

    print(f"Saved model to: {output_path}")


if __name__ == "__main__":
    main()
