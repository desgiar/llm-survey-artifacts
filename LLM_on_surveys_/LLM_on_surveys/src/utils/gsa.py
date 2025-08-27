# usenix/gsa.py
import json, os, re, importlib, sys
from typing import List, Optional, Tuple

import requests


import config as _CFG

# Read config values safely (falls back to env/defaults if missing)
GSA_API_URL         = getattr(_CFG, "GSA_API_URL", "").strip()
GSA_API_KEY         = getattr(_CFG, "GSA_API_KEY", "").strip()
GSA_TIMEOUT         = int(getattr(_CFG, "GSA_TIMEOUT", os.getenv("GSA_TIMEOUT", "60")))
GSA_CALL_MODULE     = getattr(_CFG, "GSA_CALL_MODULE", os.getenv("GSA_CALL_MODULE", "")).strip()
GSA_SYSTEM_PROMPT   = getattr(_CFG, "GSA_SYSTEM_PROMPT",
                              "You are an expert assistant that synthesizes multiple answers into one coherent response.")
GSA_PROMPT_TEMPLATE = getattr(_CFG, "GSA_PROMPT_TEMPLATE", """You are assisting in analyzing expert survey responses.

Below are several different answers that were given to the same open-ended question. Each answer may highlight different aspects, overlap in content, or even contain contradictions.

-----
{answers_block}
-----

Task:
1) Read all answers carefully.
2) Identify common themes and key insights across them.
3) Resolve contradictions by clarifying what multiple viewpoints suggest.
4) Write a single aggregated response that:
   - preserves the diversity of viewpoints,
   - highlights recurring themes,
   - removes redundancy,
   - and clearly communicates the main ideas.

Return only the final aggregated response, written in a clear and professional style.
""")

# OpenAI settings: prefer your common.get_api_key("OpenAI"); fallback to env
def _get_openai_key() -> str:
    try:
        from common import get_api_key
    except ImportError:
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
        try:
            from common import get_api_key
        except Exception:
            get_api_key = None
    try:
        return (get_api_key("OpenAI") if get_api_key else os.getenv("OPENAI_API_KEY", "")).strip()
    except Exception:
        return os.getenv("OPENAI_API_KEY", "").strip()

OPENAI_MODEL       = os.getenv("GSA_OPENAI_MODEL", "gpt-4.1").strip()
OPENAI_TEMPERATURE = float(os.getenv("GSA_OPENAI_TEMPERATURE", "0.2"))

SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')

def _normalize_resp_to_text(resp) -> Optional[str]:
    if resp is None:
        return None
    if isinstance(resp, str):
        return resp.strip() or None
    if isinstance(resp, dict):
        if "output_text" in resp and resp["output_text"]:
            return str(resp["output_text"]).strip() or None
        if "text" in resp and resp["text"]:
            return str(resp["text"]).strip() or None
        # Chat Completions style
        try:
            choices = resp.get("choices") or []
            if choices and "message" in choices[0] and "content" in choices[0]["message"]:
                return choices[0]["message"]["content"].strip() or None
        except Exception:
            pass
        for k in ("content", "message", "answer"):
            if k in resp and isinstance(resp[k], str) and resp[k].strip():
                return resp[k].strip()
    # SDK object best-effort
    try:
        text = getattr(resp, "output_text", None)
        if text and text.strip():
            return text.strip()
    except Exception:
        pass
    return None

def _build_user_prompt(question_id: str, persona: str, texts: List[str]) -> str:
    # Plain-text prompt + plain-text answers block
    lines = []
    for i, t in enumerate(texts, 1):
        t = (t or "").strip()
        if not t:
            continue
        lines.append(f"[Answer {i}]\n{t}\n")
    answers_block = "\n".join(lines).strip()
    header = f"Question ID: {question_id}\nPersona: {persona}\n\n"
    return header + GSA_PROMPT_TEMPLATE.format(answers_block=answers_block)

def _openai_summarize(question_id: str, texts: List[str], model: str, persona: str) -> Optional[str]:
    """
    Calls OpenAI Responses API via HTTP using key from common.get_api_key('OpenAI') (or env).
    """
    key = _get_openai_key()
    if not key or not texts:
        return None
    try:
        url = "https://api.openai.com/v1/responses"
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        body = {
            "model": OPENAI_MODEL,
            "input": [
                {"role": "system", "content": GSA_SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(question_id, persona, texts)},
            ],
            "temperature": OPENAI_TEMPERATURE,
        }
        r = requests.post(url, headers=headers, json=body, timeout=GSA_TIMEOUT)
        if r.status_code != 200:
            return None
        data = r.json()
        txt = data.get("output_text")
        if txt and txt.strip():
            return txt.strip()
        # Fallback parse
        try:
            items = data.get("output", [])
            if items and isinstance(items, list):
                parts = items[0].get("content", [])
                for p in parts:
                    if p.get("type") in ("output_text", "text") and p.get("text"):
                        return p["text"].strip()
        except Exception:
            pass
    except Exception:
        return None
    return None

def _module_call_summarize(question_id: str, texts: List[str], model: str, persona: str) -> Optional[str]:
    """Use your models.<x>.call_api(conversation) if provided via GSA_CALL_MODULE."""
    if not GSA_CALL_MODULE:
        return None
    try:
        mod = importlib.import_module(GSA_CALL_MODULE)
        call_api = getattr(mod, "call_api")
        conversation = [
            {"role": "system", "content": GSA_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(question_id, persona, texts)}
        ]
        resp = call_api(conversation)
        return _normalize_resp_to_text(resp)
    except Exception:
        return None

def call_gsa_api(question_id: str, texts: List[str], model: str, persona: str) -> Tuple[Optional[str], str]:
    """
    Returns (aggregated_text, source) with source ∈ {"api","module","openai","unavailable"}.
    Priority:
      1) Custom HTTP API (GSA_API_URL)
      2) Your module call_api (GSA_CALL_MODULE)
      3) OpenAI Responses API (common/env)
      4) If all fail -> (None, "unavailable")
    """
    # 1) Custom endpoint
    if GSA_API_URL:
        try:
            headers = {"Content-Type": "application/json"}
            if GSA_API_KEY:
                headers["Authorization"] = f"Bearer {GSA_API_KEY}"
            payload = {"question_id": question_id, "texts": texts, "model": model, "persona": persona}
            r = requests.post(GSA_API_URL, headers=headers, json=payload, timeout=GSA_TIMEOUT)
            if r.status_code == 200:
                data = r.json()
                at = data.get("aggregated_text")
                if at and at.strip():
                    return at.strip(), "api"
        except Exception:
            pass

    # 2) Your wrapper module
    at = _module_call_summarize(question_id, texts, model, persona)
    if at and at.strip():
        return at.strip(), "module"

    # 3) OpenAI Responses API
    at = _openai_summarize(question_id, texts, model, persona)
    if at and at.strip():
        return at.strip(), "openai"

    # 4) No fallback
    return None, "unavailable"

