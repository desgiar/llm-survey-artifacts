from google import genai
from common import get_api_key

PROVIDER = "Gemini"
MODEL_NAME = "gemini-2.0-pro-exp-02-05"

def call_api(messages):
    key = get_api_key(PROVIDER)
    client = genai.Client(api_key=key)
    # Combine messages into a single string (adjust formatting if needed)
    prompt = "\n".join(msg["content"] for msg in messages)
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )
    return response

if __name__ == "__main__":
    test_messages = [
        {"role": "system", "content": "System message for Gemini pro."},
        {"role": "user", "content": "User message for Gemini pro."}
    ]
    result = call_api(test_messages)
    print(result.text)

