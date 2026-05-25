# server.py
import os
import sys
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch
# Import local architecture modules
import config
from gpt_model import GPTLanguageModel

app = FastAPI(title="DEBUGGING Local C++ Transformer Autocomplete Engine")

# =====================================================================
# 1. CORS MIDDLEWARE (Fixes Pre-flight OPTIONS Handshake Layers)
# =====================================================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================================
# 2. SANITY CHECK: CORE CHARACTERS ALIGNMENT VALIDATION
# =====================================================================
print("============== 🔍 INITIALIZING TELEMETRY ============== ")
print(f"📦 Vocab Size registered in config: {config.VOCAB_SIZE}")
print(f"🎯 First 10 characters in map: {repr(config.CHARS[:10])}")
print(f"🎯 Last 10 characters in map: {repr(config.CHARS[-10:])}")

# Quick verify that critical operators map cleanly
for test_char in ['\n', ';', '{', '}', 'w', 'h', 'i', 'l', 'e']:
    if test_char not in config.STOI:
        print(f"⚠️ CRITICAL DISCREPANCY: Character '{repr(test_char)}' is MISSING from your config.py CHARS array!")
    else:
        print(f"   [OK] '{test_char}' -> Integer Index {config.STOI[test_char]}")

# =====================================================================
# 3. INITIALIZE AND MOUNT AI NEURAL WEIGHTS
# =====================================================================
print(f"\n🖥️ Loading Transformer Model Weights on Device: {config.DEVICE.upper()}")
model = GPTLanguageModel()

try:
    model.load_state_dict(torch.load('cpp_gpt_weights.pt', map_location=config.DEVICE))
    model.to(config.DEVICE)
    model.eval() # Freeze tracking parameters
    print("✅ Local inference pipeline armed and listening safely.")
except Exception as e:
    print(f"❌ FAILED TO INITIALIZE MODEL PARAMS: {e}")
    sys.exit(1)
print("======================================================= \n")


class CompletionRequest(BaseModel):
    text: str

# =====================================================================
# 4. DEEP-DEBUGGING AUTOCOMPLETE ENDPOINT API
# =====================================================================
@app.post("/v1/autocomplete")
def autocomplete(payload: CompletionRequest):
    print("\n--- 🛑 NEW INCOMING AUTOCOMPLETE REQUEST ---")
    
    # 🕵️ Telemetry Step A: Inspect raw browser string delivery
    raw_incoming_text = payload.text
    print(f"📥 RAW RECEIVED FROM BROWSER (Last 60 chars):\n\"\"\"\n{raw_incoming_text[-60:]}\n\"\"\"")
    
    # Slice incoming context matching your architecture window block limit
    context_window = raw_incoming_text[-config.BLOCK_SIZE:]
    print(f"✂️ Cropped Context Window String Length: {len(context_window)} characters")
    
    # 🕵️ Telemetry Step B: Inspect vector tokenization mapping paths
    encoded_input = config.ENCODE(context_window)
    print(f"🔢 Encoded Token Integer Array (Length: {len(encoded_input)}):\n{encoded_input}")
    
    # Check for dropped characters out of scope
    if len(context_window) != len(encoded_input):
        dropped_chars = [c for c in context_window if c not in config.STOI]
        print(f"⚠️ WARNING: Tokenizer skipped {len(context_window) - len(encoded_input)} unrecognized characters: {repr(dropped_chars)}")

    if not encoded_input:
        print("🛑 Request Aborted: Encoded input tensor resulted in empty matrix array.")
        return {"completion": ""}
        
    # Build the computational input matrix block
    x = torch.tensor([encoded_input], dtype=torch.long, device=config.DEVICE)
    
    # 🕵️ Telemetry Step C: Execute structural transformer prediction loop
    print("🧠 Triggering model forward evaluation pass...")
    with torch.no_grad():
        generated_indices = model.generate(x, max_new_tokens=config.MAX_NEW_TOKENS)[0].tolist()
        
    print(f"✨ Model Execution Complete. Total sequence length returned: {len(generated_indices)} integers.")
    
    # 🚨 STRUCTURAL FIX: Extract and isolate ONLY the newly predicted integers.
    # This prevents character mismatch indexing shifts from scrambling your output.
    new_tokens_only = generated_indices[len(encoded_input):]
    print(f"🔮 Newly Predicted Token Array (Length: {len(new_tokens_only)}):\n{new_tokens_only}")
    
    # Convert token arrays back into human string formats
    completion_text = config.DECODE(new_tokens_only)
    print(f"📤 TRANSLATED TEXT SUGGESTION:\n\"\"\"\n{completion_text}\n\"\"\"")
    print("---------------------------------------------\n")
    
    return {"completion": completion_text}

# =====================================================================
# 5. STATIC FILE HOOKS (Serves index.html outside templates)
# =====================================================================
@app.get("/")
def serve_index():
    index_path = "index.html" 
    if os.path.exists(index_path):
        return FileResponse(index_path)
    
    # Fallback path if index is sitting inside public/
    fallback_path = os.path.join("public", "index.html")
    if os.path.exists(fallback_path):
        return FileResponse(fallback_path)
        
    return {"error": f"Could not find index.html in the root directory or inside public/ folder."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8080)