# LLM from Scratch

A learning project on how GPT-style language models work, from basic PyTorch operations to a small character-level Transformer that generates text. It is based on freeCodeCamp course material.

## Files

| File | Purpose |
|---|---|
| `torch-examples.ipynb` | Short PyTorch examples: tensors, softmax, embeddings, matrix multiplication |
| `bigram.ipynb` | A simple bigram language model used as a starting point |
| `v1.ipynb` | The character-level GPT-style model: training, saving and text generation |
| `data-extract.py` | Samples OpenWebText archives into train and validation text files |
| `vocab.txt` | Characters used to build the GPT model's vocabulary |
| `wizard_of_oz.txt` | Small text dataset used for training |

## How the model works

1. Each character is converted to an integer token.
2. Token and position embeddings represent each character and its place in the sequence.
3. Transformer blocks apply causal multi-head self-attention and a feed-forward network, with pre-layer normalization and residual connections.
4. The model is trained to predict the next character using cross-entropy loss.
5. New text is sampled one character at a time using temperature and top-k.

## Model settings (`v1.ipynb`)

| Setting | Value |
|---|---|
| Context length | 64 characters |
| Batch size | 32 |
| Embedding size | 128 |
| Attention heads | 4 |
| Transformer layers | 3 |
| Dropout | 0.1 |
| Training steps | 500 |
| Optimizer | AdamW with warmup and cosine decay |
| Training text | First 50,000 characters of the dataset, split 90/10 |

## Run it

```bash
git clone https://github.com/Yashmaheshwari0502/LLM-from-Scratch.git
cd LLM-from-Scratch
pip install torch numpy notebook
jupyter notebook v1.ipynb
```

Run the cells in order. The GPT notebook uses CUDA, Apple MPS or the CPU, whichever is available. Training saves the model as `model-01.pkl`.

`data-extract.py` is optional. It needs the packages in `requirements.txt` and a local `openwebtext` folder, and it overwrites `vocab.txt`.

## Limitations

This is a small model for learning. It trains briefly on a small amount of text, so do not expect consistently coherent output.
