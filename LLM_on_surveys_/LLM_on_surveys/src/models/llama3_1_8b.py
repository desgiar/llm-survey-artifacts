import requests
from common import get_api_key

PROVIDER = "LlaMA"
MODEL_NAME = "llama3.1-8b"
API_URL = "https://api.apillm.com/chat/completions"

def call_api(messages):
    key = get_api_key(PROVIDER)
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME,
        "messages": messages
    }
    try:
        response = requests.post(API_URL, json=payload, headers=headers)
        return response.json()
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    test_messages = [
        {"role": "system", "content": "System message for llama3.1-8b."},
        {"role": "user", "content": "User message for llama3.1-8b."}
    ]
    result = call_api(test_messages)
    print(result)

