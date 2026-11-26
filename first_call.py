import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

payload = {
    "model": "llama3.2",
    "prompt": "In two sentences, explain how AI makes impact on embedded systems.",
    "stream": False,
}

response = requests.post(OLLAMA_URL, json=payload, timeout=120)
response.raise_for_status()

data = response.json()
print(data["response"])
