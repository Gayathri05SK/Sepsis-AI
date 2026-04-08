"""
diagnostic_v2.py
"""
import os, requests, json
from dotenv import load_dotenv
load_dotenv()

def test_claudia():
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    print(f"\n--- Testing Anthropic (Key starts with {key[:8]}) ---")
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json"
    }
    # Basic payload
    data = {
        "model": "claude-3-haiku-20240307",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "Hi"}]
    }
    r = requests.post(url, headers=headers, json=data)
    print(f"Status: {r.status_code}")
    print(f"Response: {r.text[:500]}")

def test_gemini():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    print(f"\n--- Testing Gemini (Key starts with {key[:8]}) ---")
    # Try v1beta first
    model = "gemini-1.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    data = {"contents": [{"parts": [{"text": "Hi"}]}]}
    r = requests.post(url, json=data)
    print(f"v1beta Status: {r.status_code}")
    print(f"v1beta Response: {r.text[:500]}")
    
    # Try v1
    url_v1 = f"https://generativelanguage.googleapis.com/v1/models/{model}:generateContent?key={key}"
    r_v1 = requests.post(url_v1, json=data)
    print(f"v1 Status: {r_v1.status_code}")
    print(f"v1 Response: {r_v1.text[:500]}")

if __name__ == "__main__":
    test_claudia()
    test_gemini()
