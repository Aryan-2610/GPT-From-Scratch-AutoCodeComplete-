import os
import json

ext_path = "./local-cpp-transformer-copilot"
os.makedirs(ext_path, exist_ok=True)

# 1. Package configuration profile
manifest = {
    "name": "local-cpp-transformer-copilot",
    "displayName": "Local C++ Transformer Autocomplete",
    "description": "Autoregressive ghost-text predictions served via a custom PyTorch GPT model architecture",
    "version": "1.0.0",
    "engines": {"vscode": "^1.75.0"},
    "categories": ["Other"],
    "activationEvents": ["onLanguage:cpp"],
    "main": "./extension.js",
    "contributes": {
        "inlineCompletionProviders": [{"language": "cpp"}]
    }
}

with open(os.path.join(ext_path, "package.json"), "w") as f:
    json.dump(manifest, f, indent=4)

# 2. Complete low-overhead client integration wrapper
engine_script = """
const vscode = require('vscode');
const http = require('http');

function activate(context) {
    const provider = {
        async provideInlineCompletionItems(document, position) {
            if (document.languageId !== 'cpp') return [];

            // Grab local prefix lines matching block context parameters
            const range = new vscode.Range(new vscode.Position(0, 0), position);
            const promptText = document.getText(range);
            if (!promptText.trim()) return [];

            return new Promise((resolve) => {
                const data = JSON.stringify({ text: promptText });
                
                const options = {
                    hostname: '127.0.0.1',
                    port: 8000,
                    path: '/autocomplete',
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                        'Content-Length': Buffer.byteLength(data)
                    }
                };

                const req = http.request(options, (res) => {
                    let body = '';
                    res.on('data', (chunk) => body += chunk);
                    res.on('end', () => {
                        try {
                            const result = JSON.parse(body);
                            if (result.completion) {
                                const item = new vscode.InlineCompletionItem(result.completion);
                                item.range = new vscode.Range(position, position);
                                resolve([item]);
                            } else {
                                resolve([]);
                            }
                        } catch (e) {
                            resolve([]);
                        }
                    });
                });

                req.on('error', () => resolve([]));
                req.write(data);
                req.end();
            });
        }
    };

    context.subscriptions.push(
        vscode.languages.registerInlineCompletionItemProvider(
            { scheme: 'file', language: 'cpp' },
            provider
        )
    );
}

function deactivate() {}

module.exports = { activate, deactivate };
"""

with open(os.path.join(ext_path, "extension.js"), "w") as f:
    f.write(engine_script)

print("System configuration complete! Extension subdirectory populated cleanly.")