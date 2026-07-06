# config.py
import os
import io
import zipfile
import torch

# =====================================================================
# 1. HYPERPARAMETERS & CONFIGURATION HUB
# =====================================================================
BATCH_SIZE = 32
BLOCK_SIZE = 512
MAX_ITERS = 5000
EVAL_INTERVAL = 500
LEARNING_RATE = 3e-4
N_EMBD = 512
N_HEAD = 8
N_LAYER = 8
DROPOUT = 0.2
MAX_SEMICOLONS = 5

# =====================================================================
# 2. VOCABULARY & TOKENIZER MAPPING
# =====================================================================
# Exact 154-character vocabulary array compiled from training dataset
CHARS = [
    '\t', '\n', ' ', '!', '"', '#', '$', '%', '&', "'", '(', ')', '*', '+', ',', '-', '.', '/',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '<', '=', '>', '?', '@',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q',
    'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '[', '\\', ']', '^', '_', '`',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q',
    'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '{', '|', '}', '~', '\xa0', '²', '×',
    'è', 'é', 'ő', 'ū', 'ů', 'ɒ', 'ə', 'ʊ', 'ˈ', 'ː', 'α', 'π', 'ϕ', '–', '—', '‘', '’',
    '“', '”', '…', 'Ω', '←', '↑', '→', '↓', '∑', '−', '∗', '√', '≡', '≤', '⌈', '⌉',
    '⌊', '⌋', '─', '│', '┌', '┐', '└', '┘', '┼', '═', '➞', '⨯', '「', '」',
    '数', '果', '独', '苹', '\ufeff', '🇮', '🇳'
]

VOCAB_SIZE = len(CHARS)
STOI = { ch: i for i, ch in enumerate(CHARS) }
ITOS = { i: ch for i, ch in enumerate(CHARS) }

def encode(s):
    """Converts a string into a list of integer token IDs."""
    return [STOI[c] for c in s if c in STOI]

def decode(l):
    """Converts a list of integer token IDs back into a string."""
    return ''.join([ITOS[i] for i in l])

# =====================================================================
# 3. ROBUST WEIGHTS LOADER
# =====================================================================
def load_model_weights(model, weights_path='cpp_gpt_weights', device='cpu'):
    """
    Loads trained model weights into the GPTLanguageModel without modifying
    any existing files on disk. Handles unzipped PyTorch archive directories
    cleanly by streaming them into an in-memory ZIP buffer.
    """
    if os.path.isdir(weights_path):
        # Stream unzipped archive directory into an in-memory zip file
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(weights_path):
                for f in files:
                    file_path = os.path.join(root, f)
                    # PyTorch archives require files to be under a top-level directory
                    rel_path = os.path.relpath(file_path, weights_path)
                    arcname = os.path.join('archive', rel_path)
                    zi = zipfile.ZipInfo.from_file(file_path, arcname, strict_timestamps=False)
                    with open(file_path, 'rb') as fp:
                        zf.writestr(zi, fp.read())
        buf.seek(0)
        state_dict = torch.load(buf, map_location=device)
    elif os.path.isfile(weights_path):
        state_dict = torch.load(weights_path, map_location=device)
    else:
        raise FileNotFoundError(f"Could not find model weights at: {weights_path}")

    model.load_state_dict(state_dict)
    model.eval()
    return model
