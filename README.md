# LLM from Scratch

A learning project on how GPT-style language models work, from basic PyTorch operations to a small character-level Transformer that generates text. It is based on freeCodeCamp course material.

## Files

| File | Purpose |
|---|---|
| `torch-examples.ipynb` | Short PyTorch examples. One saved cell ends in an `IndexError`, so run cells individually |
| `bigram.ipynb` | A bigram baseline: predicts the next character from the current one only |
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
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch numpy notebook
jupyter notebook v1.ipynb
```

Run the cells in order. The GPT notebook uses CUDA, Apple MPS or the CPU, whichever is available. Training saves the model as `model-01.pkl`.

`data-extract.py` is optional. It needs the packages in `requirements.txt` and a local `openwebtext` folder, and it overwrites `vocab.txt`.

## Results

One run of `v1.ipynb` with PyTorch 2.15 on Apple MPS took about 35 seconds. The model has 1,308,288 parameters. Results vary between runs.

| Step | Train loss | Validation loss |
|---|---|---|
| 0 | 8.6171 | 8.6241 |
| 100 | 3.5098 | 3.4731 |
| 250 | 2.5141 | 2.4803 |
| 450 | 2.4025 | 2.3830 |

## Limitations

After 500 steps the model has picked up spacing, punctuation and some short words, but most of its output is not real English. The vocabulary in `vocab.txt` is also much larger than this dataset needs. More steps and more text are the natural next things to try.
