# word2vec-numpy (Skip-Gram + Negative Sampling)

Pure NumPy implementation of a standard word2vec variant: **Skip-Gram with Negative Sampling (SGNS)**.

## What is implemented

- End-to-end SGNS training loop in NumPy:
  - forward pass
  - loss (binary cross-entropy form of negative sampling objective)
  - analytical gradients
  - SGD parameter updates
- Automatic download of a **text8 excerpt** for training data
- Vectorized minibatch training (no PyTorch/TensorFlow)
- Basic nearest-neighbor evaluation with cosine similarity

## Files

- `dataset.py`: download, tokenization, vocabulary, subsampling, skip-gram pairs, negative sampling, batch iterator
- `word2vec.py`: vectorized SGNS model + `train_batch` update
- `train.py`: training CLI and optimization loop
- `eval.py`: nearest-neighbor lookup

## Setup

```bash
python -m pip install -r requirements.txt
```

## Train

```bash
python train.py --epochs 2 --excerpt-tokens 200000 --batch-size 256 --embedding-dim 100 --num-negatives 5
```

## Evaluate

```bash
python eval.py --model artifacts/word2vec_sgns.npz --query king --top-k 10
```

## Reproducible quick run

```bash
python train.py --epochs 1 --excerpt-tokens 100000 --batch-size 256 --embedding-dim 50 --num-negatives 5
python eval.py --model artifacts/word2vec_sgns.npz --query the --top-k 8
```

## Gradient formulas used

For center word embedding $v_c$, positive context embedding $u_o$, and negative embeddings $u_{k}$:

- Positive logit: $z_{pos} = u_o^T v_c$
- Negative logits: $z_{neg,k} = u_k^T v_c$

Loss per sample:

$$
\mathcal{L} = -\log(\sigma(z_{pos})) - \sum_{k=1}^{K}\log(\sigma(-z_{neg,k}))
$$

Gradients:

$$
\frac{\partial \mathcal{L}}{\partial v_c} = (\sigma(z_{pos}) - 1)u_o + \sum_{k=1}^{K}\sigma(z_{neg,k})u_k
$$

$$
\frac{\partial \mathcal{L}}{\partial u_o} = (\sigma(z_{pos}) - 1)v_c
$$

$$
\frac{\partial \mathcal{L}}{\partial u_k} = \sigma(z_{neg,k})v_c
$$

The implementation applies these gradients in a **vectorized minibatch** form and uses `np.add.at` to safely accumulate updates for repeated token indices.

## Notes

- `W_in` is exported as the primary embedding matrix.
- Subsampling and negative sampling are included for standard word2vec behavior.
- Default hyperparameters are chosen to run quickly on CPU for demonstration.

## Submission checklist (public GitHub)

- [ ] Repository includes: `dataset.py`, `word2vec.py`, `train.py`, `eval.py`, `README.md`, `requirements.txt`
- [ ] README explains the objective function and gradient derivation (included above)
- [ ] Training command runs end-to-end and writes `artifacts/word2vec_sgns.npz`
- [ ] Evaluation command loads the saved model and returns nearest neighbors
- [ ] Be prepared to explain in follow-up:
  - Why SGNS is used instead of full softmax
  - How negative sampling distribution ($P(w)^{3/4}$) is built and used
  - Why `np.add.at` is required for repeated indices in vectorized updates
  - Time/memory trade-offs and alternatives (CBOW, hierarchical softmax, alias sampling)
