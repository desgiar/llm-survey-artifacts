import json
import datetime
import re
import os
import sys
import time, random
import requests
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from common import get_api_key

from prompts.prompts_exp1 import MESSAGES, CONDITIONAL, ADDITIONAL, NEXT_MESSAGES
from prompts.prompts_exp2 import MESSAGES


from models.openai_gpt4 import call_api as openai_gpt4_call
from models.openai_gpt4o import call_api as openai_gpt4o_call
from models.llama3_1_8b import call_api as llama_8b_call
from models.llama3_2_3b import call_api as llama_3b_call
from models.gemini_flash import call_api as gemini_flash_call
from models.gemini_pro import call_api as gemini_pro_call
from models.deepseek import call_api as deepseek_call


# -----------------------------
# Helper functions
# -----------------------------
def generate_filename(model_name):
    filename = model_name.lower().replace(" ", "_").replace("-", "_").replace(".", "") + ".json"
    return filename

class CustomEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, datetime.datetime):
            return o.isoformat()
        if hasattr(o, '__dict__'):
            return o.__dict__
        return super().default(o)

def extract_question_id(question_text):
    match = re.match(r"\(Q[\d\.]+\)", question_text)
    if match:
        return match.group(0)
    return question_text[:10]

# -----------------------------
# API call throttling, retries, and timeout
# -----------------------------
_last_call_time = {}
_executor = ThreadPoolExecutor(max_workers=4)  # limit to avoid flooding

def _call_with_timeout(func, *args, timeout=120, **kwargs):
    """Run func(*args, **kwargs) in a thread and enforce a hard timeout (seconds)."""
    future = _executor.submit(func, *args, **kwargs)
    try:
        return future.result(timeout=timeout)
    except FuturesTimeout:
        future.cancel()
        raise TimeoutError(f"Model call exceeded {timeout}s")

def call_api_delayed(api_func, conversation, delay=0.0, max_retries=6, initial_backoff=5.0, timeout=120):
    """
    Throttle BEFORE calling the API so the response returns immediately.
    delay = minimum seconds between calls to the same api_func.
    Includes retries with exponential backoff, honors Retry-After, and enforces a hard timeout.
    """
    now = time.monotonic()
    last = _last_call_time.get(api_func, 0.0)
    wait_needed = max(0.0, delay - (now - last))
    if wait_needed > 0:
        print(f"Throttling {wait_needed:.2f}s before API call…", flush=True)
        time.sleep(wait_needed)

    attempt = 0
    backoff = float(initial_backoff)

    while attempt < max_retries:
        try:
            print("→ Sending request…", flush=True)
            resp = _call_with_timeout(api_func, conversation, timeout=timeout)
            _last_call_time[api_func] = time.monotonic()
            print("← Received response.", flush=True)
            return resp

        except Exception as e:
            attempt += 1

            # Try to pull HTTP details, if present
            retry_after = None
            status = None
            try:
                if hasattr(e, "response") and e.response is not None:
                    status = getattr(e.response, "status_code", None)
                    headers = getattr(e.response, "headers", {}) or {}
                    retry_after = headers.get("Retry-After")
            except Exception:
                pass

            base_wait = float(retry_after) if retry_after else backoff
            wait = base_wait + random.uniform(0, 0.5 * base_wait)  # jitter

            print(f"API call failed (attempt {attempt}, status={status}): {e}", flush=True)
            if attempt < max_retries:
                print(f"Retrying in {wait:.1f}s…", flush=True)
                time.sleep(wait)
                backoff *= 2
            else:
                print("Max retries reached. Moving on.", flush=True)
                return {"error": str(e), "status": status}


# -----------------------------
# Section processing
# -----------------------------
def process_section(section, system_prompt, call_api, delay, retrieve_batches=False):
    """
    Processes a list of questions (a section) by calling the API for each question sequentially.
    Returns (responses, exhausted).
    """
    responses = {}
    exhausted = False

    for idx, question in enumerate(section, 1):
        qid = extract_question_id(question["content"])
        print(f"[{time.strftime('%H:%M:%S')}] Starting {qid} ({idx}/{len(section)}) …", flush=True)

        conversation = [{"role": "system", "content": system_prompt}, question]
        response = call_api_delayed(
            call_api,
            conversation,
            delay=delay,
            max_retries=6,
            initial_backoff=5.0,
            timeout=120,  # hard timeout per request
        )

        print(f"[{time.strftime('%H:%M:%S')}] Done {qid}", flush=True)

        if retrieve_batches and isinstance(response, dict):
            if response.get("processing_status") != "ended":
                batch_id = response.get("id")
                if batch_id:
                    print(f"Retrieving completed batch for id: {batch_id}", flush=True)
                    response = retrieve_claude_batch_by_id(batch_id)

        if isinstance(response, dict) and "error" in response and "RESOURCE_EXHAUSTED" in response["error"]:
            print(f"Quota exhausted on question: {question['content']}", flush=True)
            exhausted = True
            break

        responses[qid] = {"question": question["content"], "response": response}

    return responses, exhausted

# -----------------------------
# Main
# -----------------------------
def main():
    if MESSAGES and MESSAGES[0]["role"] == "system":
        system_prompt = MESSAGES[0]["content"]
    else:
        raise ValueError("No system prompt found in MESSAGES")

    model_calls = {
        "OpenAI GPT-4": openai_gpt4_call,
        "OpenAI GPT-4o": openai_gpt4o_call,
        "Llama 3.1 8B": llama_8b_call,
        "Llama 3.2 3B": llama_3b_call,
        "Gemini Flash": gemini_flash_call,
        "Gemini Pro": gemini_pro_call,
        "DeepSeek": deepseek_call,
       
    }

    results = {}

    for model_name, call_api in model_calls.items():
        print(f"\nProcessing model: {model_name}", flush=True)
        model_result = {}
        exhausted = False

        # Per-model throttle (seconds between calls)
        delay_for_model = 12.0 if model_name == "Gemini pro" else 2.2

        # Process MESSAGES (skip the system prompt)
        messages_section = MESSAGES[1:]
        messages_responses, exhausted = process_section(
            messages_section, system_prompt, call_api, delay_for_model, retrieve_batches
        )
        model_result["MESSAGES"] = messages_responses

        if exhausted:
            model_result["error"] = "Quota exhausted while processing MESSAGES."
            results[model_name] = model_result
            continue

        results[model_name] = model_result

        filename = generate_filename(model_name)
        with open(filename, "w") as f:
            json.dump(model_result, f, indent=4, cls=CustomEncoder)
        print(f"Wrote {filename}", flush=True)

    with open("results.json", "w") as f:
        json.dump(results, f, indent=4, cls=CustomEncoder)
    print("Wrote results.json", flush=True)

# -----------------------------
# Entry point
# -----------------------------
if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
