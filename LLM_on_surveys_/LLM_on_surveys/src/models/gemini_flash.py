from google import genai
from common import get_api_key

PROVIDER = "Gemini"
MODEL_NAME = "gemini-2.0-flash"

def call_api(messages):
    key = get_api_key(PROVIDER)
    client = genai.Client(api_key=key)
    # Combine messages into a single string
    prompt = "\n".join(msg["content"] for msg in messages)
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )
    return response

if __name__ == "__main__":
    test_messages = [
        {"role": "system", "content": "System message for Gemini flash."},
        {"role": "user", "content": "User message for Gemini flash."}
    ]
    result = call_api(test_messages)
    print(result.text)

