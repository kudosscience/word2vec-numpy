from __future__ import annotations

import numpy as np

EPSILON = 1e-12


class SGNSWord2Vec:
    def __init__(self, vocab_size: int, embedding_dim: int, seed: int) -> None:
        random_state = np.random.default_rng(seed)
        init_range = 0.5 / embedding_dim

        self.W_in = random_state.uniform(
            low=-init_range,
            high=init_range,
            size=(vocab_size, embedding_dim),
        ).astype(np.float32)

        self.W_out = np.zeros((vocab_size, embedding_dim), dtype=np.float32)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        clipped = np.clip(x, -15.0, 15.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def train_batch(
        self,
        centers: np.ndarray,
        contexts: np.ndarray,
        negatives: np.ndarray,
        learning_rate: float,
    ) -> float:
        batch_size = centers.shape[0]

        center_vectors = self.W_in[centers]
        context_vectors = self.W_out[contexts]
        negative_vectors = self.W_out[negatives]

        positive_logits = np.einsum("bd,bd->b", center_vectors, context_vectors)
        negative_logits = np.einsum("bd,bkd->bk", center_vectors, negative_vectors)

        positive_sigmoid = self._sigmoid(positive_logits)
        negative_sigmoid = self._sigmoid(negative_logits)

        positive_loss = -np.log(positive_sigmoid + EPSILON)
        negative_loss = -np.sum(np.log(1.0 - negative_sigmoid + EPSILON), axis=1)
        loss = np.mean(positive_loss + negative_loss)

        positive_delta = (positive_sigmoid - 1.0).astype(np.float32)
        negative_delta = negative_sigmoid.astype(np.float32)

        grad_center = (
            positive_delta[:, None] * context_vectors
            + np.einsum("bk,bkd->bd", negative_delta, negative_vectors)
        )
        grad_context = positive_delta[:, None] * center_vectors
        grad_negative = negative_delta[:, :, None] * center_vectors[:, None, :]

        inv_batch_size = 1.0 / float(batch_size)
        grad_center *= inv_batch_size
        grad_context *= inv_batch_size
        grad_negative *= inv_batch_size

        np.add.at(self.W_in, centers, -learning_rate * grad_center)
        np.add.at(self.W_out, contexts, -learning_rate * grad_context)

        flat_negatives = negatives.reshape(-1)
        flat_grad_negative = grad_negative.reshape(-1, grad_negative.shape[-1])
        np.add.at(self.W_out, flat_negatives, -learning_rate * flat_grad_negative)

        return float(loss)

    def get_embeddings(self) -> np.ndarray:
        return self.W_in
