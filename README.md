# Local C++ Copilot Engine (Custom GPT from Scratch)

An end-to-end, locally hosted C++ code autocomplete engine powered by a custom-built, character-level Generative Pre-trained Transformer (GPT).

Instead of wrapping external APIs (like OpenAI), this project focuses on engineering a Large Language Model from first principles. It includes a custom implementation of Multi-Head Self-Attention, a bespoke data collection pipeline, and a real-time FastAPI inference backend integrated with a custom browser-based IDE.

---

## ⚠️ Project Status & Scope

This project serves as an architectural proof-of-concept for a locally running GPT-style code assistant.

The current model operates under intentionally constrained resources:

- **Context Window:** 256 tokens
- **Parameter Count:** ~10.7M
- **Tokenizer:** Character-level
- **Inference:** Local CPU/MPS/CUDA support

The model performs well at:

- Predicting C++ syntax patterns
- Completing boilerplate code
- Local competitive programming snippets
- Short-range coding structures

Current limitations:

- Does not reliably generate long, complete algorithms
- Limited global understanding due to short context size
- Character-level tokenization reduces efficiency

The objective of this repository is to demonstrate the full machine learning engineering lifecycle:

- Building a GPT architecture from mathematical foundations
- Constructing custom preprocessing pipelines
- Training a language model
- Deploying inference locally
- Building an IDE-like user experience

---

# Engineering Highlights

## GPT Architecture Built From Scratch

Implemented the complete decoder-only Transformer architecture directly in PyTorch without using high-level transformer libraries.

Features:

- Causal Masking
- Query / Key / Value projections
- Multi-Head Self-Attention
- Residual Connections
- Feed Forward Networks
- Layer Normalization
- Positional Embeddings

---

## Custom Tokenizer & Data Pipeline

Engineered a complete preprocessing workflow:

- Scrapes C++ repositories from GitHub
- Extracts `.cpp` files
- Removes unreadable Unicode characters
- Shuffles files to reduce style bias
- Generates a single unified training corpus
- Creates a custom character-to-integer mapping

Dataset sources include:

- LeetCode solutions
- Codeforces repositories
- Striver A2Z sheet implementations
- Additional algorithm repositories

Repository count:

**50+ curated repositories**

---

## Real-Time Inference Backend

Built a lightweight local inference API using FastAPI.

Optimizations:

- `torch.no_grad()` execution
- Dynamic device selection:
  - CPU
  - CUDA
  - Apple MPS
- Early stopping token limits
- Efficient tensor generation loops

---

## VS Code-Style Ghost Text Interface

Created a lightweight IDE-inspired frontend using vanilla HTML/CSS/JS.

Features:

- Transparent text overlay
- Debounced API calls
- Live autocomplete
- Tab-to-accept functionality
- Ghost text rendering

---

# 🧠 Neural Network Architecture

The model follows a decoder-only GPT architecture trained on curated C++ code.

| Component | Value |
|------------|--------|
| Vocabulary Size | ~90+ characters |
| Context Window | 256 |
| Embedding Dimension | 384 |
| Attention Heads | 6 |
| Transformer Layers | 6 |
| Dropout | 0.2 |
| Total Parameters | ~10.7M |

---

## Self-Attention Mechanism

The model's core intelligence comes from a custom Multi-Head Self-Attention implementation.

Pipeline:

1. Convert input characters into embeddings
2. Generate:
   - Query matrix (Q)
   - Key matrix (K)
   - Value matrix (V)
3. Compute attention scores:

```math
Attention(Q,K,V)
=
softmax\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
```

4. Apply lower triangular masking:

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

This causal mask ensures predictions only depend on previously observed tokens.

---

# 🛠️ Tech Stack

### Machine Learning

- PyTorch
- Torch.nn

### Backend

- Python
- FastAPI
- Uvicorn
- Pydantic

### Data Processing

- OS
- Zipfile
- Pickle

---

# ⚙️ System Pipeline

## 1. Dataset Preparation

### `prepare_dataset.py`

Responsibilities:

- Download targeted GitHub repositories
- Extract `.cpp` files
- Remove unsupported Unicode characters
- Shuffle file ordering
- Create a large training corpus
- Generate tokenizer vocabulary

Output:

```text
dataset.txt
vocab.pkl
```

---

## 2. Model Architecture

### `gpt_model.py`

Defines the neural architecture.

Major components:

```python
Head
MultiHeadAttention
FeedForward
Block
GPTLanguageModel
```

Responsibilities:

- Token embeddings
- Position embeddings
- Attention computation
- Transformer blocks
- Final prediction layer

---

## 3. Training Loop

Training performed locally or in Google Colab.

Configuration:

- Optimizer: AdamW
- Loss Function: Cross Entropy
- Iterations: 5000+

## 4. Inference Server

### `server.py`

Responsibilities:

- Load model weights
- Select hardware backend
- Convert text → tensors
- Generate predictions
- Convert predictions → text

API Endpoint:

```http
POST /v1/autocomplete
```

Example request:

```json
{
    "prompt":"vector<int> nums"
}
```

Example response:

```json
{
    "completion":";"
}
```

---

## 5. Frontend Interface

### `index.html`

Responsibilities:

- Capture keyboard input
- Send last 256 characters
- Receive predictions
- Overlay ghost text
- Handle Tab acceptance

---


```

---

# ▶️ Installation

Clone repository:

```bash
git clone https://github.com/yourusername/local-cpp-copilot.git

cd local-cpp-copilot
```

Install dependencies:

```bash
pip install torch fastapi uvicorn pydantic
```

---

# ▶️ Run Training

```bash
python train.py
```

---

# ▶️ Start Backend Server

```bash
uvicorn server:app --reload
```

Backend:

```text
http://localhost:8000
```

---

# ▶️ Run Frontend

Open:

```text
frontend/index.html
```

Or use:

```bash
python -m http.server
```

---

# 🔮 Future Roadmap

## Context Expansion

Increase:

```text
256 → 1024 tokens
```

Benefits:

- Better long-range dependency tracking
- Improved understanding of class structures
- Better variable consistency

---

Examples:

```cpp
#include
std::
vector
unordered_map
```

become single tokens, increasing effective context length.


---

## Improved Training Corpus

Planned additions:

- More algorithm repositories
- System design codebases
- Open-source C++ projects
- Competitive programming archives

---

```
"Build the model, understand the math, own the entire pipeline."
```
# GPT-From-Scratch-AutoCodeComplete-
