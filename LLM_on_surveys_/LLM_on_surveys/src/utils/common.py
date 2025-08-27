import random

API_KEYS = {
    "OpenAI": "YOUR_API_KEY",
    "LlaMA": "YOUR_API_KEY",
    "Gemini": "YOUR_API_KEY",
    "Deepseek": "YOUR_API_KEY",

}



def get_api_key(provider):
    keys = API_KEYS.get(provider, [])
    if not keys:
        raise ValueError(f"No API keys for provider: {provider}")
    return random.choice(keys)

