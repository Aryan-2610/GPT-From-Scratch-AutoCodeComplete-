# test.py
import sys
import torch
import config
import gpt_model

def main():
  
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Loading 10.7M Transformer model on device: {device.upper()}...")
    
    model = gpt_model.GPTLanguageModel()
    model = model.to(device)
    try:
        config.load_model_weights(model, weights_path='cpp_gpt_weights', device=device)
        print("✅ Model weights loaded successfully!")
    except Exception as e:
        print(f" Error loading model weights: {e}")
        return

    model.eval()

    print("Instructions: Enter any C++ snippet or function header.")
    print("The model uses a sliding window (max 512 tokens) and predicts")
    print("the completion until 5 statements (semicolons) are reached.")
    print("Type 'q' or 'quit' on an empty prompt to exit.")


    # Support one-shot mode via command line arguments for testing
    if len(sys.argv) > 1 and sys.argv[1] == '--once':
        prompt_text = "int main() {"
        if len(sys.argv) > 2:
            prompt_text = " ".join(sys.argv[2:])
        run_completion(model, prompt_text, device)
        return

    while True:
        try:
            prompt_text = input("Enter C++ prompt > ")
            if prompt_text.strip().lower() in ('q', 'quit', 'exit'):
                print("Exiting Terminal Tester. Goodbye!")
                break
            if not prompt_text.strip():
                continue
            
            run_completion(model, prompt_text, device)
        except (KeyboardInterrupt, EOFError):
            print("\nExiting Terminal Tester. Goodbye!")
            break

def run_completion(model, prompt_text, device, max_new_tokens=100):
    # 1. Encode prompt into integer token IDs
    encoded = config.encode(prompt_text)
    if not encoded:
        print("⚠️ Warning: Could not encode prompt (no valid C++ characters found).")
        return

    # 2. SLIDING WINDOW: crop context window to at most config.BLOCK_SIZE tokens
    if len(encoded) > config.BLOCK_SIZE:
        print(f"ℹ️ Prompt length ({len(encoded)}) exceeds block size ({config.BLOCK_SIZE}). Applying sliding window...")
        encoded = encoded[-config.BLOCK_SIZE:]

    # 3. Convert to PyTorch tensor with batch dimension (1, T)
    x = torch.tensor([encoded], dtype=torch.long, device=device)

    # 4. Generate continuation
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=max_new_tokens)[0].tolist()

    # 5. Decode and format output
    full_text = config.decode(out)
    prompt_cropped = config.decode(encoded)
    completion = full_text[len(prompt_cropped):]

    print(f"{prompt_cropped}\033[92m{completion}\033[0m")
  
    print(f"Stats: Generated {len(completion)} characters | Semicolons: {completion.count(';')}\n")

if __name__ == '__main__':
    main()
