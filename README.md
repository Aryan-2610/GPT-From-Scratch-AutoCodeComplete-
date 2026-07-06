# Local C++ Copilot Engine (Custom GPT from Scratch)

**Author:** Aryan Gupta ([@Aryan-2610](https://github.com/Aryan-2610))  
**Repository:** [Aryan-2610/GPT-From-Scratch-AutoCodeComplete-](https://github.com/Aryan-2610/GPT-From-Scratch-AutoCodeComplete-)

An end-to-end, locally hosted C++ code autocomplete engine powered by a custom-built, character-level Generative Pre-trained Transformer (GPT). 

Instead of wrapping external APIs or relying on pre-built transformer libraries, this project focuses on engineering a Large Language Model from first principles—including Multi-Head Self-Attention, causal masking, custom data preprocessing, a zero-dependency Python inference server, and a sleek web IDE.

---

## 🚀 Model Architecture & Training Results

The model follows a custom decoder-only Transformer architecture trained on a curated corpus of `6,444` clean C++ source files (`~7.98 MB`) consolidated from 20 competitive programming and data structures & algorithms repositories (including Striver's A2Z DSA Sheet, LeetCode solutions, and competitive programming archives).

### Hyperparameters
```python
batch_size = 32      # Reduced to save VRAM for the larger block_size
block_size = 512     # Increased context window
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200

# Scaled for ~11M parameters
n_embd = 384         # Reduced from 512
n_head = 6           # Adjusted so n_embd / n_head = 64
n_layer = 6          # Reduced from 8

dropout = 0.2
torch.manual_seed(1337)
```

### Performance & Stats
* **Training Corpus:** `6,444` clean `.cpp` files (`7.98 MB`) across 20 repositories
* **Total Parameters:** `10.93M`
* **Training Loss:** `0.3646`
* **Validation Loss:** `0.6895`
* **Tokenizer:** Character-level (`127` unique tokens)
* **Context Window:** `512` tokens

---

## 🧠 What Was Built From Scratch

1. **Transformer Architecture (`gpt_model.py`)**: Built entirely in PyTorch using first principles:
   * Multi-Head Self-Attention with causal lower-triangular masking
   * Query, Key, and Value projections
   * Feed-Forward Networks, Layer Normalization, and Residual Connections
2. **Data Pipeline & Vocabulary (`config.py`)**: Character-to-integer mappings, strict `.cpp` file filtering with quality guardrails (skipping trivial snippets < 15 chars or massive files > 50,000 chars), explicit structural boundary delimiters (`// START_FILE:` and `// END_FILE`) to teach program boundaries, and in-memory zip archive streaming to cleanly load model weights without filesystem clutter.
3. **Inference Engine (`server.py`)**: A lightweight, zero-dependency local HTTP server running on port `8080`. Implements a **Sliding Window** approach (`[-512:]`) and early stopping on semicolons to generate clean C++ completions.
4. **Interactive Web IDE (`ide.html`)**: A responsive dark-mode AI Studio with glassmorphism, syntax coloring, and debounced ghost text predictions. Press `[TAB]` to accept AI suggestions!
5. **Terminal CLI Tester (`test.py`)**: An interactive command-line interface that autocompletes code prompts with ANSI green highlighting.

---

## 🛠️ Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/Aryan-2610/GPT-From-Scratch-AutoCodeComplete-.git
cd GPT-From-Scratch-AutoCodeComplete-
```

### 2. Install Requirements
The inference engine only requires PyTorch:
```bash
pip install torch
```

### 3. Launch the Web IDE
Start the local AI server:
```bash
python3 server.py
```
Then open **[http://127.0.0.1:8080/](http://127.0.0.1:8080/)** in your web browser. Start typing C++ code, pause for 500ms, and watch glowing green autocompletions appear!

### 4. Run the Terminal Tester
To test autocompletions directly in your command line:
```bash
python3 test.py
```

---

## 🎯 Project Philosophy

> *"Build the model, understand the math, own the entire pipeline."*

Designed and engineered by **Aryan Gupta** to demonstrate the complete machine learning engineering lifecycle from mathematical foundations to full-stack local deployment.
