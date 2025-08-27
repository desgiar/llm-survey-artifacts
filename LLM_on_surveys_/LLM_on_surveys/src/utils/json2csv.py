import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

# -----------------------------
# Extraction & cleaning helpers
# -----------------------------

def extract_response(response: Any) -> str:
    """
    Recursively extracts text content from heterogeneous response objects.
    Tries special keys first, then known candidate/choice paths.
    """
    if not response:
        return ""

    # Dive into special containers if present
    if isinstance(response, dict):
        for special in ("MESSAGES", "Q29", "ADDITIONAL", "NEXT_MESSAGES"):
            if special in response:
                candidate = extract_response(response[special])
                if candidate:
                    return candidate

    # If it's a list, try the first element
    if isinstance(response, list):
        return extract_response(response[0]) if response else ""

    # Vendor-shaped payloads
    if isinstance(response, dict):
        # Gemini-ish
        if "candidates" in response:
            try:
                return response["candidates"][0]["contents"]["parts"][0]["text"]
            except (IndexError, KeyError, TypeError):
                pass
        # OpenAI-ish
        if "choices" in response:
            try:
                return response["choices"][0]["message"]["content"]
            except (IndexError, KeyError, TypeError):
                pass

        # Flattened keys from logs or exports
        for key in response:
            if isinstance(key, str):
                if key.startswith("response-candidates-0-contents-parts-0-text"):
                    return response[key]
                if key.startswith("response-choices-0-message-content"):
                    return response[key]

    # Fallback: if it's a plain string, return it
    if isinstance(response, str):
        return response

    return ""


_Q_PREFIX = re.compile(r'^(?:\(?Q\d+[\.\d]*\)?[\):\s-]*)', flags=re.IGNORECASE)
_Q_ANY = re.compile(r'\(?Q\d+[\.\:\)]*\)?', flags=re.IGNORECASE)
_EXPERT = re.compile(r'Expert\s*\d+\s*[:\-]*\s*', flags=re.IGNORECASE)
_LEAD_NUM = re.compile(r'^\s*\d+\s*[\.\:\)]*\s*')

def clean_answer(answer: str) -> str:
    """Remove a leading Q marker like '(Q1)', 'Q1:', 'Q1)' at the start."""
    return _Q_PREFIX.sub('', answer)

def clean_all_prefixes(answer: str) -> str:
    """
    Remove Q markers anywhere, 'Expert X:' labels, and leading numbering.
    """
    answer = _Q_ANY.sub('', answer)
    answer = _EXPERT.sub('', answer)
    answer = _LEAD_NUM.sub('', answer)
    return answer.strip()

def parse_responses(answer_text: str) -> List[str]:
    """
    Split answer_text into individual responses using simple numbering patterns.
    If no numbering is found, return one cleaned response.
    """
    pattern = r'\d+[\.\)]\s*(.*?)\s*(?=\d+[\.\)]|$)'
    chunks = re.findall(pattern, answer_text, flags=re.DOTALL)
    if chunks:
        return [clean_all_prefixes(c) for c in chunks if c.strip()]
    cleaned = clean_all_prefixes(answer_text.strip())
    return [cleaned] if cleaned else []

def parse_q5_response(answer_text: str) -> List[str]:
    """
    Specialized parser for Q5 (ranges and 'more/less than' phrases → normalized).
    """
    pattern = (
        r'(?:^|\n)\s*(?:Expert\s*\d+\s*[:\-]?\s*)?'
        r'\d+\s*[\.:\)\-]\s*(.*?)\s*(?=(?:\n\s*(?:Expert\s*\d+\s*[:\-]?\s*)?\d+\s*[\.:\)\-]|$))'
    )
    chunks = re.findall(pattern, answer_text, flags=re.DOTALL)
    def _normalize(s: str) -> str:
        s = s.strip()
        s = re.sub(r'(?i)(more\s*than|greater\s*than)', '>', s)
        s = re.sub(r'(?i)(less\s*than|fewer\s*than)', '<', s)
        s = _Q_ANY.sub('', s).strip()
        return s

    if chunks:
        return [_normalize(c) for c in chunks]
    cleaned = clean_all_prefixes(answer_text.strip())
    cleaned = re.sub(r'(?i)(more\s*than|greater\s*than)', '>', cleaned)
    cleaned = re.sub(r'(?i)(less\s*than|fewer\s*than)', '<', cleaned)
    return [cleaned]

# -----------------------------
# I/O helpers
# -----------------------------

def read_template_headers(template_csv: Path) -> List[str]:
    """Read the first row from the survey CSV template (Q identifiers)."""
    with template_csv.open('r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = next(reader)
    return headers

def get_additional_messages(additional_source: Dict[str, Any]) -> List[Any]:
    """
    From an 'Additional' section, collect values whose keys start with 'Next_messages'.
    """
    msgs = []
    for k, v in additional_source.items():
        if isinstance(k, str) and k.lower().startswith("next_messages"):
            if isinstance(v, list):
                msgs.extend(v)
            elif isinstance(v, dict):
                msgs.append(v)
    return msgs

# -----------------------------
# Core transformation
# -----------------------------

def process_results_json(results_file: Path, template_csv: Path, output_csv: Path) -> None:
    """
    Processes the final JSON file that contains data from multiple models.
    Adds a 'Model' column and emits one row per inferred responder.
    """
    template_headers = read_template_headers(template_csv)

    with results_file.open('r', encoding='utf-8') as f:
        data = json.load(f)

    rows: List[Dict[str, str]] = []

    # Expect: top-level keys are model names
    for model_name, model_data in (data or {}).items():
        answer_dict: Dict[str, List[str]] = {}

        # 1) Primary: MESSAGES block
        messages = model_data.get("MESSAGES", {})
        if isinstance(messages, dict):
            for key, details in messages.items():
                normalized_key = str(key).strip("()").strip()
                response_obj = (details or {}).get("response", {})
                answer_text = extract_response(response_obj)

                if normalized_key == "Q5":
                    responses_list = parse_q5_response(answer_text)
                else:
                    responses_list = parse_responses(answer_text)
                answer_dict[normalized_key] = responses_list

                # Q29 Additional handling
                if normalized_key == "Q29":
                    additional_section = None
                    if isinstance(details, dict) and "Additional" in details:
                        additional_section = details["Additional"]
                    elif isinstance(response_obj, dict) and "Additional" in response_obj:
                        additional_section = response_obj["Additional"]

                    if isinstance(additional_section, dict):
                        additional_msgs = get_additional_messages(additional_section)
                        for idx, msg in enumerate(additional_msgs, start=1):
                            if isinstance(msg, dict) and "response" in msg:
                                add_resp = extract_response(msg.get("response", {}))
                            else:
                                add_resp = extract_response(msg)
                            add_responses = parse_responses(add_resp)
                            answer_dict[f"Q29_Add_{idx}"] = add_responses

        # 2) Secondary: other top-level shapes
        for key, value in model_data.items():
            if key == "MESSAGES":
                continue
            normalized_key = str(key).strip("()").strip()

            if isinstance(value, dict) and "question" in value and "response" in value:
                answer_text = extract_response(value["response"])
                answer_dict[normalized_key] = parse_responses(answer_text)

            elif isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    nsk = str(sub_key).strip("()").strip()
                    if isinstance(sub_value, dict) and "response" in sub_value:
                        answer_text = extract_response(sub_value["response"])
                    else:
                        answer_text = extract_response(sub_value)
                    answer_dict[nsk] = parse_responses(answer_text)

            else:
                answer_dict[normalized_key] = parse_responses(str(value))

        # Merge headers with discovered keys (keep template order first)
        extra_keys = [k for k in answer_dict.keys() if k not in template_headers]
        headers = list(template_headers) + extra_keys
        final_headers = ["Model"] + headers

        # Determine max number of persona rows for this model
        max_rows = max((len(v) for v in answer_dict.values()), default=1)

        for i in range(max_rows):
            row = {h: "" for h in headers}
            for h in headers:
                vals = answer_dict.get(h, [])
                if i < len(vals):
                    row[h] = vals[i]
            row["Model"] = model_name
            rows.append(row)

    # Write CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=final_headers)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] CSV written → {output_csv}")


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert multi-model JSON results into a flat CSV using a survey template."
    )
    p.add_argument("--results-json", required=True,
                   help='Path to results JSON (e.g., "YOUR_PATH/results.json").')
    p.add_argument("--template-csv", required=True,
                   help='Path to survey template CSV with Q headers (e.g., "YOUR_PATH/survey.csv").')
    p.add_argument("--output-csv", required=True,
                   help='Output CSV path (e.g., "YOUR_PATH/final_results.csv").')
    return p.parse_args()

def main() -> None:
    args = parse_args()
    results = Path(args.results_json)
    template = Path(args.template_csv)
    output = Path(args.output_csv)

    if not results.exists():
        raise FileNotFoundError(f"Results JSON not found: {results}")
    if not template.exists():
        raise FileNotFoundError(f"Template CSV not found: {template}")

    process_results_json(results, template, output)

if __name__ == "__main__":
    main()
