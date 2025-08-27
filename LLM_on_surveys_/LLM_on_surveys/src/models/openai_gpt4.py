omport requests
from common import get_api_key

PROVIDER = "OpenAI"
MODEL_NAME = "gpt-4"
API_URL = "https://api.openai.com/v1/chat/completions"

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
        {"role": "system", "content": "Test system message."},
        {"role": "user", "content": "Test user message."}
    ]
    result = call_api(test_messages)
    print(result)

