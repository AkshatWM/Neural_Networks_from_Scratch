# Neural Networks from Scratch

A from-scratch journey through language modeling and deep learning.

This repository rebuilds the fundamental components of modern language models from first principles, starting with statistical n-grams and progressing toward recurrent neural networks, LSTMs, GRUs, and Transformers.

The goal is not just to use deep learning frameworks, but to understand how the underlying algorithms work mathematically and computationally.

```md
Building:
n-grams → MLP → RNN → LSTM → GRU → Transformer → GPT
```

## Recent Works-
* XOR Gate NN
* Bigram (Count based)
* MLP
* BPE tokenizer
* RNN
* LSTM
* GRU
* Transformer(GPT)

> **Note:** The BPE tokenizer in `my_tokenizer/` has a standalone Rust
> counterpart, written from the same [minbpe](https://github.com/karpathy/minbpe)
> baseline but roughly 11.7x faster. It lives in its own repository so it can be
> built and installed independently: [AkshatWM/bpetokenizer](https://github.com/AkshatWM/bpetokenizer).

## Installation

Clone the repository:

```bash
git clone <repo-url>
cd neural-networks-from-scratch

pip install -r requirements.txt
```
## Project Structure

```md
Learning_Neural_Networks_From_Scratch
├── checkpoints/
│   └── tokenizer/       
│
├── datasets/
│   ├── input.json
│   ├── names.txt
│   ├── taylorswift.txt
│   └── tinyphilosopher.txt
│
├── fundamentals/
│   ├── xor_network/
│   ├── bigram_language_model/
│   └── mlp/
│
├── my_tokenizer/
│   ├── gpt_bpe_tokenizer/
│   └── __init__.py
│
├── notebooks/
│   ├── bigram.ipynb
│   ├── GPT4tokenizer.ipynb
│   ├── rnn.ipynb
│   ├── lstm.ipynb
│   └── gru.ipynb
│
├── sequence_models/
│   ├── rnn_language_model/
│   ├── lstm/
│   └── gru/
│
├── transformers/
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