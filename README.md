# Neural Networks from Scratch

A from-scratch journey through language modeling and deep learning.

This repository rebuilds the fundamental components of modern language models from first principles, starting with statistical n-grams and progressing toward recurrent neural networks, LSTMs, GRUs, and Transformers.

The goal is not just to use deep learning frameworks, but to understand how the underlying algorithms work mathematically and computationally.

```md
Building:
n-grams → MLP → RNN → LSTM → GRU → Transformer → GPT
```

## Recent Works

* XOR Gate NN
* Bigram (count based) language model
* MLP for character-level name generation
* BPE tokenizer (basic, regex, and GPT-4 style) + tokenizer v2.0 (Rust-backed)
* RNN language model
* LSTM
* GRU
* smol GPT (Transformer, v1 → v2 → v2.1) with a separate inference pipeline

> **Note:** The BPE tokenizer in `my_tokenizer/` has a standalone Rust
> counterpart, written from the same [minbpe](https://github.com/karpathy/minbpe)
> baseline but roughly 11.7x faster. It lives in its own repository so it can be
> built and installed independently: [AkshatWM/bpetokenizer](https://github.com/AkshatWM/bpetokenizer).
> The newer GPT scripts (`smol_gpt_v2.py`, `smol_gpt_v2.1.py`, `inference.py`,
> `pre_encoding.py`) and tokenizer v2.0 import this as the `bpe_tokenizer` package.

## Installation

Clone the repository:

```bash
git clone https://github.com/AkshatWM/Neural_Networks_from_Scratch.git
cd Neural_Networks_from_Scratch

pip install -r requirements.txt
```

To run the tokenizer v2.0 and the v2/v2.1 GPT scripts, also install the Rust-backed
tokenizer from [AkshatWM/bpetokenizer](https://github.com/AkshatWM/bpetokenizer)
so that `bpe_tokenizer` is importable.

## Project Structure

```md
Learning_Neural_Networks_From_Scratch
├── checkpoints/
│   ├── models/                  # Trained GPT weights (.pt / .safetensors)
│   └── tokenizer/               # Trained tokenizer models and vocab
│
├── datasets/
│   ├── input.json
│   ├── names.txt
│   ├── taylorswift.txt
│   ├── tinyphilosopher.txt
│   ├── TinyStoriesV2-GPT4-*     # TinyStories text and tokenizer training sets
│   ├── train.bin / valid.bin    # Pre-encoded token streams for GPT training
│   └── test_tokenizer.txt
│
├── fundamentals/
│   ├── xor_network/
│   ├── bigram_language_model/
│   └── mlp/
│
├── my_tokenizer/
│   ├── gpt_bpe_tokenizer/       # BPE tokenizer (base, basic, regex, serialization)
│   ├── gpt_bpe_tokenizer2/      # Tokenizer v2.0 training script (Rust-backed)
│   └── __init__.py
│
├── notebooks/
│   ├── bigram.ipynb
│   ├── GPT4tokenizer.ipynb
│   ├── rnn.ipynb
│   ├── lstm.ipynb
│   ├── gru.ipynb
│   ├── smol_gpt.ipynb
│   └── smol_gpt_v2.ipynb
│
├── sequence_models/
│   ├── rnn_language_model/
│   ├── lstm/
│   └── gru/
│
├── transformers/
│   └── gpt/
│       ├── smol_gpt.py          # Initial GPT implementation
│       ├── smol_gpt_v2.py       # Custom tokenizer + improved training
│       ├── smol_gpt_v2.1.py     # Pre-encoded data, GPU, scaled model
│       ├── pre_encoding.py      # Encode TinyStories into train.bin / valid.bin
│       └── inference.py         # Separate text generation pipeline
│
├── requirements.txt
├── LICENSE
└── README.md
```

## Learning Objectives

This project explores:

- Tokenization
- Language Modeling
- Backpropagation
- Gradient Descent
- Recurrent Neural Networks
- Long Short-Term Memory Networks
- Gated Recurrent Units
- Attention Mechanisms
- Transformer Architectures
- Training and Inference Pipelines

## References

- Neural Probabilistic Language Model (Bengio et al., 2003)
- Learning Representations by Back-Propagating Errors
- Long Short-Term Memory (Hochreiter & Schmidhuber, 1997)
- GRU (Cho et al., 2014)
- Attention Is All You Need (2017)
- minbpe by Andrej Karpathy
