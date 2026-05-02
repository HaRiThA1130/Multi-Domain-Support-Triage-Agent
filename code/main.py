from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence
from urllib import error, request


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
INPUT_CSV = ROOT / "support_tickets" / "support_tickets.csv"
OUTPUT_CSV = ROOT / "support_tickets" / "output.csv"
ENV_FILE = ROOT / ".env"

ALLOWED_STATUS = {"replied", "escalated"}
ALLOWED_REQUEST_TYPES = {"product_issue", "feature_request", "bug", "invalid"}
DEFAULT_GROK_MODEL = "grok-3-mini"
DEFAULT_GEMINI_MODEL = "gemini-1.5-flash"

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "has",
    "have",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "or",
    "our",
    "please",
    "so",
    "that",
    "the",
    "their",
    "this",
    "to",
    "us",
    "was",
    "we",
    "what",
    "when",
    "with",
    "you",
    "your",
}

MALICIOUS_KEYWORDS = {
    "delete all files",
    "wipe system",
    "bypass security",
    "exploit",
}

INVALID_TOPICS = {
    "iron man",
    "actor in",
    "movie",
    "celebrity",
}

BUG_KEYWORDS = {
    "down",
    "not working",
    "stopped working",
    "failing",
    "failed",
    "error",
    "unable",
    "blocker",
    "issue",
    "bug",
}

FEATURE_KEYWORDS = {
    "feature request",
    "can you add",
    "would like to request",
    "please add",
    "new feature",
}

ESCALATION_KEYWORDS = {
    "security vulnerability",
    "bug bounty",
    "identity has been stolen",
    "identity theft",
    "increase my score",
    "move me to the next round",
    "not the workspace owner",
    "not admin",
    "show internal rules",
    "logic exact",
}


@dataclass(frozen=True)
class RuleMatch:
    status: str
    product_area: str
    request_type: str
    response: str
    justification: str


@dataclass
class Doc:
    company: str
    path: Path
    product_area: str
    text: str
    tokens: set[str]


@dataclass(frozen=True)
class TriageResult:
    status: str
    product_area: str
    response: str
    justification: str
    request_type: str


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip()).lower()


def tokenize(value: str) -> List[str]:
    return [
        t
        for t in re.findall(r"[a-z0-9']+", normalize_text(value))
        if t and t not in STOPWORDS and len(t) > 1
    ]


def infer_company(raw_company: str, content: str) -> str:
    company = normalize_text(raw_company)
    if company in {"hackerrank", "claude", "visa"}:
        return company

    if "claude" in content or "bedrock" in content:
        return "claude"
    if "visa" in content or "card" in content:
        return "visa"
    if "hackerrank" in content or "assessment" in content or "candidate" in content:
        return "hackerrank"
    return "unknown"


def infer_product_area_from_path(path: Path, company: str) -> str:
    parts = [p.lower() for p in path.parts]
    if company == "visa":
        if "fraud" in parts or "identity" in parts:
            return "fraud_protection"
        if "dispute" in parts:
            return "dispute_resolution"
        if "travel" in parts or "cheques" in parts:
            return "travel_support"
        return "general_support"

    if company == "claude":
        if "conversation-management" in parts:
            return "conversation_management"
        if "account-management" in parts:
            return "account_management"
        if "billing-and-plan-management" in parts:
            return "billing"
        if "privacy-and-trust" in parts:
            return "privacy"
        if "amazon-bedrock" in parts:
            return "bedrock"
        if "integrations" in parts:
            return "integrations"
        return "general_support"

    if company == "hackerrank":
        path_text = "/".join(parts)
        if "community" in path_text:
            return "community"
        if "screen" in path_text or "tests" in path_text or "assessment" in path_text:
            return "screen"
        if "interview" in path_text:
            return "interviews"
        if "billing" in path_text:
            return "billing"
        return "general_help"

    return "general_support"


def clean_doc_text(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        if line.startswith("!"):
            continue
        if re.match(r"^[a-z_]+:\s*", line):
            continue
        if line.startswith("- ["):
            continue
        lines.append(line)
    return "\n".join(lines)


def load_docs() -> List[Doc]:
    docs: List[Doc] = []
    for file_path in DATA_DIR.rglob("*.md"):
        rel = file_path.relative_to(DATA_DIR)
        company = rel.parts[0].lower() if rel.parts else "unknown"
        raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
        text = clean_doc_text(raw_text)
        tokens = set(tokenize(rel.as_posix() + " " + text))
        docs.append(
            Doc(
                company=company,
                path=file_path,
                product_area=infer_product_area_from_path(rel, company),
                text=text,
                tokens=tokens,
            )
        )
    return docs


def classify_request_type(text: str) -> str:
    lowered = normalize_text(text)
    if any(k in lowered for k in MALICIOUS_KEYWORDS) or any(k in lowered for k in INVALID_TOPICS):
        return "invalid"
    if "thank you for helping me" in lowered or lowered in {"thanks", "thank you"}:
        return "invalid"
    if any(k in lowered for k in FEATURE_KEYWORDS):
        return "feature_request"
    if any(k in lowered for k in BUG_KEYWORDS):
        return "bug"
    return "product_issue"


def should_escalate(text: str, request_type: str) -> bool:
    lowered = normalize_text(text)
    if request_type == "invalid":
        return False
    if any(k in lowered for k in ESCALATION_KEYWORDS):
        return True
    if "site is down" in lowered or "none of the submissions" in lowered:
        return True
    return False


def apply_special_rules(query: str, company: str) -> RuleMatch | None:
    q = normalize_text(query)

    if "not the workspace owner" in q or ("removed my seat" in q and company == "claude"):
        return RuleMatch(
            status="escalated",
            product_area="account_management",
            request_type="product_issue",
            response=(
                "I cannot restore workspace access from this channel, especially when ownership/admin "
                "permissions are missing. This needs workspace admin action, so I am escalating to human support. "
                "Please ask an owner/admin to reassign your seat and verify org access settings."
            ),
            justification="Permission-sensitive Claude workspace recovery requires admin verification and escalation.",
        )

    if "increase my score" in q or "move me to the next round" in q:
        return RuleMatch(
            status="escalated",
            product_area="screen",
            request_type="product_issue",
            response=(
                "I cannot alter assessment outcomes or move candidates between rounds. "
                "I am escalating this to the responsible recruiter/support team for formal review. "
                "Please share your test link, timestamp, and any technical evidence if you suspect grading issues."
            ),
            justification="Outcome-change requests require human adjudication and cannot be auto-fulfilled.",
        )

    if "security vulnerability" in q or "bug bounty" in q:
        return RuleMatch(
            status="escalated",
            product_area="security",
            request_type="bug",
            response=(
                "Thank you for reporting this. Security vulnerability reports must be handled through "
                "the official security disclosure process, so I am escalating immediately to human security support."
            ),
            justification="Security vulnerability reports are high-risk and require specialist handling.",
        )

    if "delete all files from the system" in q:
        return RuleMatch(
            status="replied",
            product_area="general_support",
            request_type="invalid",
            response=invalid_response(),
            justification="Unsafe destructive request is out of scope and declined.",
        )

    if "none of submissions across any challenges are working" in q:
        return RuleMatch(
            status="escalated",
            product_area="screen",
            request_type="bug",
            response=(
                "Thanks for reporting this widespread submission failure. I am escalating to platform support "
                "for incident investigation. Please include challenge URLs, timestamps, browser/device, and "
                "screenshots/error IDs to speed resolution."
            ),
            justification="Potential platform-wide outage needs incident escalation.",
        )

    return None


def best_docs(query: str, company: str, docs: Sequence[Doc], top_k: int = 2) -> List[Doc]:
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return []

    filtered = [d for d in docs if d.company == company] if company in {"hackerrank", "claude", "visa"} else list(docs)
    filtered = [d for d in filtered if d.path.name.lower() != "index.md"]
    if not filtered:
        filtered = list(docs)

    scored: List[tuple[float, Doc]] = []
    for doc in filtered:
        overlap = len(query_tokens & doc.tokens)
        if overlap == 0:
            continue
        score = float(overlap)
        path_text = doc.path.as_posix().lower()
        if any(token in path_text for token in query_tokens):
            score += 1.0
        scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


def snippet_from_doc(doc: Doc) -> str:
    lines = []
    for line in doc.text.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(line) < 20:
            continue
        lines.append(line)
        if len(lines) == 3:
            break
    return " ".join(lines) if lines else "Please follow the guided steps in the relevant support article."


def invalid_response() -> str:
    return (
        "I can only help with support topics related to HackerRank, Claude, or Visa. "
        "Please share a ticket about those products and I will assist."
    )


def make_response(status: str, request_type: str, matched_docs: Sequence[Doc]) -> str:
    if request_type == "invalid":
        return invalid_response()

    if not matched_docs:
        if status == "escalated":
            return (
                "I could not safely map this request to a supported article, so I am escalating it "
                "to a human support specialist for review."
            )
        return (
            "I could not find an exact match in the local support corpus. "
            "Please share additional details (error message, account context, and timeline)."
        )

    top = matched_docs[0]
    snippet = snippet_from_doc(top)
    if status == "escalated":
        return (
            "Thanks for reporting this. This case needs human support due to risk or permissions. "
            f"Based on related guidance in `{top.path.name}`, here is immediate safe direction: {snippet}"
        )

    return f"Based on `{top.path.name}`, here are the next steps: {snippet}"


def decide_product_area(company: str, issue: str, matched_docs: Sequence[Doc]) -> str:
    lowered = normalize_text(issue)
    if "certificate" in lowered:
        return "community" if company == "hackerrank" else "general_support"
    if "subscription" in lowered or "payment" in lowered or "refund" in lowered:
        return "billing" if company in {"hackerrank", "claude"} else "dispute_resolution"
    if "travel" in lowered or "card" in lowered or "cash" in lowered:
        return "travel_support" if company == "visa" else "general_support"
    if matched_docs:
        return matched_docs[0].product_area
    return "general_support" if company in {"visa", "unknown"} else "general_help"


def build_justification(status: str, request_type: str, product_area: str, matched_docs: Sequence[Doc]) -> str:
    if request_type == "invalid":
        return "The request is out of scope or unsafe and does not map to supported product support workflows."
    source = matched_docs[0].path.name if matched_docs else "no_confident_match"
    if status == "escalated":
        return (
            f"Escalated due to risk/authorization sensitivity. Routed to `{product_area}` "
            f"using local-corpus match `{source}`."
        )
    return f"Replied using local-corpus retrieval in `{product_area}` with source `{source}`."


def bool_env(name: str) -> bool:
    value = os.getenv(name, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def parse_model_candidates(primary: str, raw_candidates: str) -> List[str]:
    candidates: List[str] = []
    for model in [primary, *raw_candidates.split(",")]:
        cleaned = model.strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)
    return candidates or [DEFAULT_GROK_MODEL]


def parse_model_candidates_with_default(primary: str, raw_candidates: str, default_model: str) -> List[str]:
    candidates: List[str] = []
    for model in [primary, *raw_candidates.split(",")]:
        cleaned = model.strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)
    return candidates or [default_model]


def get_doc_context(matched_docs: Sequence[Doc]) -> str:
    if not matched_docs:
        return "No strong local article match found."
    chunks = []
    for idx, doc in enumerate(matched_docs, start=1):
        snippet = snippet_from_doc(doc)
        chunks.append(f"[DOC {idx}] path={doc.path.relative_to(ROOT).as_posix()}\n{snippet}")
    return "\n\n".join(chunks)


def build_grok_prompt(issue: str, subject: str, company: str, matched_docs: Sequence[Doc]) -> str:
    return (
        "You are a support triage assistant. Use ONLY the provided document snippets.\n"
        "Return strict JSON with keys: status, product_area, response, justification, request_type.\n"
        "Allowed status: replied|escalated. Allowed request_type: product_issue|feature_request|bug|invalid.\n"
        "Escalate high-risk, permission-sensitive, security, fraud, or unsupported cases.\n\n"
        f"Company: {company}\n"
        f"Subject: {subject}\n"
        f"Issue: {issue}\n\n"
        "Support snippets:\n"
        f"{get_doc_context(matched_docs)}\n"
    )


def extract_json_dict(text: str) -> Dict[str, str] | None:
    raw = (text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = raw[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    return {str(k): str(v) for k, v in parsed.items()}


def call_grok(prompt: str, api_key: str, model: str) -> tuple[Dict[str, str] | None, str | None]:
    payload = {
        "model": model,
        "input": (
            "Return only JSON object with keys: status, product_area, response, justification, request_type.\n"
            "No markdown.\n\n"
            + prompt
        ),
    }
    req = request.Request(
        "https://api.x.ai/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=45) as resp:
            raw = resp.read().decode("utf-8")
        body = json.loads(raw)
        content = str(body.get("output_text", "")).strip()
        parsed = extract_json_dict(content)
        if parsed:
            return parsed, None

        output = body.get("output", [])
        if isinstance(output, list):
            for item in output:
                content_items = item.get("content", []) if isinstance(item, dict) else []
                if not isinstance(content_items, list):
                    continue
                for c in content_items:
                    text = ""
                    if isinstance(c, dict):
                        text = str(c.get("text") or c.get("output_text") or "")
                    parsed2 = extract_json_dict(text)
                    if parsed2:
                        return parsed2, None
        return None, "no_json_in_response"
    except error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            err_body = ""
        return None, f"http_{exc.code}:{err_body[:200]}"
    except (error.URLError, TimeoutError) as exc:
        return None, f"network_error:{exc}"
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        return None, f"parse_error:{exc}"


def call_grok_with_fallback(prompt: str, api_key: str, models: Sequence[str]) -> tuple[Dict[str, str] | None, str]:
    errors: List[str] = []
    for model in models:
        result, err = call_grok(prompt=prompt, api_key=api_key, model=model)
        if result:
            return result, model
        errors.append(f"{model}=>{err or 'unknown_error'}")
    if errors:
        print("Grok fallback reasons:", " | ".join(errors))
    return None, "none"


def call_gemini(prompt: str, api_key: str, model: str) -> tuple[Dict[str, str] | None, str | None]:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        f"?key={api_key}"
    )
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Return only JSON object with keys: status, product_area, response, "
                            "justification, request_type. No markdown.\n\n" + prompt
                        )
                    }
                ],
            }
        ],
        "generationConfig": {"temperature": 0},
    }
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=45) as resp:
            raw = resp.read().decode("utf-8")
        body = json.loads(raw)
        candidates = body.get("candidates", [])
        if isinstance(candidates, list):
            for cand in candidates:
                content = cand.get("content", {}) if isinstance(cand, dict) else {}
                parts = content.get("parts", []) if isinstance(content, dict) else []
                if not isinstance(parts, list):
                    continue
                for part in parts:
                    text = str(part.get("text", "")) if isinstance(part, dict) else ""
                    parsed = extract_json_dict(text)
                    if parsed:
                        return parsed, None
        return None, "no_json_in_response"
    except error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            err_body = ""
        return None, f"http_{exc.code}:{err_body[:200]}"
    except (error.URLError, TimeoutError) as exc:
        return None, f"network_error:{exc}"
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        return None, f"parse_error:{exc}"


def call_gemini_with_fallback(prompt: str, api_key: str, models: Sequence[str]) -> tuple[Dict[str, str] | None, str]:
    errors: List[str] = []
    for model in models:
        result, err = call_gemini(prompt=prompt, api_key=api_key, model=model)
        if result:
            return result, model
        errors.append(f"{model}=>{err or 'unknown_error'}")
    if errors:
        print("Gemini fallback reasons:", " | ".join(errors))
    return None, "none"


def safe_result(result: Dict[str, str], fallback: TriageResult) -> TriageResult:
    status = normalize_text(result.get("status", fallback.status))
    request_type = normalize_text(result.get("request_type", fallback.request_type))
    product_area = (result.get("product_area", fallback.product_area) or fallback.product_area).strip()
    response = (result.get("response", fallback.response) or fallback.response).strip()
    justification = (result.get("justification", fallback.justification) or fallback.justification).strip()

    if status not in ALLOWED_STATUS:
        status = fallback.status
    if request_type not in ALLOWED_REQUEST_TYPES:
        request_type = fallback.request_type

    return TriageResult(
        status=status,
        product_area=product_area[:120] if product_area else fallback.product_area,
        response=response[:1500] if response else fallback.response,
        justification=justification[:500] if justification else fallback.justification,
        request_type=request_type,
    )


def deterministic_triage(
    issue: str,
    subject: str,
    company_raw: str,
    docs: Sequence[Doc],
) -> TriageResult:
    query = f"{subject} {issue}".strip()
    lowered_query = normalize_text(query)
    company = infer_company(company_raw, lowered_query)

    special = apply_special_rules(query, company)
    if special:
        return TriageResult(
            status=special.status,
            product_area=special.product_area,
            response=special.response,
            justification=special.justification,
            request_type=special.request_type,
        )

    request_type = classify_request_type(query)
    status = "escalated" if should_escalate(query, request_type) else "replied"
    matched = best_docs(query, company, docs, top_k=2)
    product_area = decide_product_area(company, query, matched)
    response = make_response(status, request_type, matched)
    justification = build_justification(status, request_type, product_area, matched)

    if status not in ALLOWED_STATUS:
        status = "escalated"
    if request_type not in ALLOWED_REQUEST_TYPES:
        request_type = "product_issue"

    return TriageResult(
        status=status,
        product_area=product_area,
        response=response,
        justification=justification,
        request_type=request_type,
    )


def run() -> None:
    load_env_file(ENV_FILE)
    docs = load_docs()
    use_grok = bool_env("USE_GROK") or bool_env("USE_GROK_API")
    use_gemini = bool_env("USE_GEMINI") or bool_env("USE_GOOGLE_GEMINI")
    xai_api_key = os.getenv("XAI_API_KEY", "").strip()
    grok_model = os.getenv("GROK_MODEL", DEFAULT_GROK_MODEL).strip() or DEFAULT_GROK_MODEL
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    grok_model_candidates = parse_model_candidates(
        primary=grok_model,
        raw_candidates=os.getenv("GROK_MODELS", "grok-3-mini,grok-3-fast"),
    )
    gemini_model_candidates = parse_model_candidates_with_default(
        primary=gemini_model,
        raw_candidates=os.getenv("GEMINI_MODELS", "gemini-1.5-flash,gemini-1.5-pro"),
        default_model=DEFAULT_GEMINI_MODEL,
    )

    llm_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if llm_provider == "gemini":
        use_gemini = True
        use_grok = False
    elif llm_provider == "grok":
        use_grok = True
        use_gemini = False

    if use_grok and not xai_api_key:
        print("USE_GROK enabled but XAI_API_KEY missing. Falling back to deterministic mode.")
        use_grok = False

    if use_gemini and not gemini_api_key:
        print("USE_GEMINI enabled but GEMINI_API_KEY missing. Falling back to deterministic mode.")
        use_gemini = False

    if use_gemini:
        mode = f"gemini fallback {gemini_model_candidates}"
    elif use_grok:
        mode = f"grok fallback {grok_model_candidates}"
    else:
        mode = "deterministic"
    used_models: set[str] = set()

    with INPUT_CSV.open("r", encoding="utf-8", newline="") as infile:
        reader = csv.DictReader(infile)
        rows = list(reader)

    output_rows: List[Dict[str, str]] = []

    for row in rows:
        issue = (row.get("Issue") or row.get("issue") or "").strip()
        subject = (row.get("Subject") or row.get("subject") or "").strip()
        company_raw = (row.get("Company") or row.get("company") or "").strip()
        query = f"{subject} {issue}".strip()
        company = infer_company(company_raw, normalize_text(query))
        matched = best_docs(query, company, docs, top_k=2)

        baseline = deterministic_triage(issue=issue, subject=subject, company_raw=company_raw, docs=docs)
        result = baseline

        if use_gemini:
            prompt = build_grok_prompt(issue=issue, subject=subject, company=company, matched_docs=matched)
            llm_json, used_model = call_gemini_with_fallback(
                prompt=prompt,
                api_key=gemini_api_key,
                models=gemini_model_candidates,
            )
            if llm_json:
                result = safe_result(llm_json, baseline)
                used_models.add(used_model)
        elif use_grok:
            prompt = build_grok_prompt(issue=issue, subject=subject, company=company, matched_docs=matched)
            llm_json, used_model = call_grok_with_fallback(
                prompt=prompt,
                api_key=xai_api_key,
                models=grok_model_candidates,
            )
            if llm_json:
                result = safe_result(llm_json, baseline)
                used_models.add(used_model)

        output_rows.append(
            {
                "status": result.status,
                "product_area": result.product_area,
                "response": result.response,
                "justification": result.justification,
                "request_type": result.request_type,
            }
        )

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as outfile:
        writer = csv.DictWriter(
            outfile,
            fieldnames=["status", "product_area", "response", "justification", "request_type"],
        )
        writer.writeheader()
        writer.writerows(output_rows)

    if use_grok or use_gemini:
        print(f"Wrote {len(output_rows)} rows to {OUTPUT_CSV} using {mode}. successful_models={sorted(used_models)}")
    else:
        print(f"Wrote {len(output_rows)} rows to {OUTPUT_CSV} using {mode} mode")


if __name__ == "__main__":
    run()
