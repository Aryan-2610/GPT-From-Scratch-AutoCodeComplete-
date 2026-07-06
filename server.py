# server.py
import os
import json
import socketserver
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import torch
import config
import gpt_model

print("Initializing C++ Autocomplete Inference Engine...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = gpt_model.GPTLanguageModel()
model = model.to(device)
config.load_model_weights(model, weights_path='cpp_gpt_weights', device=device)
model.eval()
print(f"Model loaded successfully on {device.upper()}! Listening for requests...")

class AutocompleteHandler(SimpleHTTPRequestHandler):
    def _send_cors_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

    def do_OPTIONS(self):
        self.send_response(200)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self):
        # Route root requests to our newly created ide.html or fallback to public/index.html
        if self.path in ('/', '/index.html'):
            if os.path.exists('ide.html'):
                self.path = '/ide.html'
            elif os.path.exists('public/index.html'):
                self.path = '/public/index.html'
        return super().do_GET()

    def do_POST(self):
        if self.path == '/v1/autocomplete':
            try:
                content_length = int(self.headers.get('Content-Length', 0))
                post_data = self.rfile.read(content_length).decode('utf-8')
                data = json.loads(post_data)
                prompt_text = data.get('text', '')

                if not prompt_text:
                    self.send_response(200)
                    self._send_cors_headers()
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({"completion": ""}).encode('utf-8'))
                    return

                # 1. Encode prompt into integer tokens
                encoded = config.encode(prompt_text)
                if not encoded:
                    self.send_response(200)
                    self._send_cors_headers()
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({"completion": ""}).encode('utf-8'))
                    return

                # 2. Apply SLIDING WINDOW: crop to at most config.BLOCK_SIZE tokens
                if len(encoded) > config.BLOCK_SIZE:
                    encoded = encoded[-config.BLOCK_SIZE:]

                # 3. Prepare tensor and generate completion
                x = torch.tensor([encoded], dtype=torch.long, device=device)
                with torch.no_grad():
                    # Generate up to 60 new tokens (with early stopping on semicolons)
                    out = model.generate(x, max_new_tokens=60)[0].tolist()

                # 4. Decode and extract only the newly predicted completion slice
                full_text = config.decode(out)
                prompt_cropped_text = config.decode(encoded)
                completion = full_text[len(prompt_cropped_text):]

                # 5. Send JSON response
                self.send_response(200)
                self._send_cors_headers()
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"completion": completion}).encode('utf-8'))
            except Exception as e:
                print(f"Error handling autocomplete request: {e}")
                self.send_response(500)
                self._send_cors_headers()
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

def run_server(port=8080):
    server_address = ('', port)
    httpd = ThreadingHTTPServer(server_address, AutocompleteHandler)
    print(f"\n C++ Autocomplete Server running at http://127.0.0.1:{port}/")
    print("Press Ctrl+C to stop the server.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()

if __name__ == '__main__':
    run_server()
