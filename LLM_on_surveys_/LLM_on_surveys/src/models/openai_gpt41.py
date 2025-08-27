import os, requests
from typing import List, Dict, Any, Union
from common import get_api_key

PROVIDER = "OpenAI"
MODEL_NAME = os.environ.get("GSA_OPENAI_MODEL", "gpt-4.1")
API_URL = "https://api.openai.com/v1/responses"
TEMPERATURE = float(os.environ.get("GSA_OPENAI_TEMPERATURE", "0.2"))
TIMEOUT = int(os.environ.get("GSA_TIMEOUT", "60"))

def _extract_output_text(data: Dict[str, Any]) -> str:
    if data.get("output_text"):
        return data["output_text"].strip()
    try:
        items = data.get("output", [])
        if items and isinstance(items, list):
            parts = items[0].get("content", [])
            for p in parts:
                if p.get("type") in ("output_text", "text") and p.get("text"):
                    return p["text"].strip()
    except Exception:
        pass
    return ""

def call_api(messages: List[Dict[str, str]]) -> Union[str, Dict[str, Any]]:
    """
    messages: [{"role":"system","content":"..."}, {"role":"user","content":"..."}]
    Returns {"output_text": "...", "raw": {...}} or {"error": "..."}.
    """
    key = get_api_key(PROVIDER)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {"model": MODEL_NAME, "input": messages, "temperature": TEMPERATURE}
    try:
        r = requests.post(API_URL, json=payload, headers=headers, timeout=TIMEOUT)
        r.raise_for_status()
        data = r.json()
        return {"output_text": _extract_output_text(data), "raw": data}
    except Exception as e:
        return {"error": str(e)}

