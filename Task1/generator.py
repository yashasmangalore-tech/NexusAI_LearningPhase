import re
import time
import requests
import config
from retriever import evidence_strength

SYSTEM_PROMPT = """You are an evidence-based research assistant. Answer the user's question using ONLY the numbered passages provided.

Rules:
1. End every factual statement with a citation such as [S1] or [S2][S3] naming the passage(s) that support it. Never cite a passage that does not support the statement, and never cite a number that was not provided.
2. If the passages do not contain the information needed, start your reply with "Insufficient evidence:" and briefly say what is missing. Do not guess and do not use outside knowledge, even if you know the answer. If the question asks for a specific detail (an exact number, an account number, a private motive, a complete list) that no passage states, that is insufficient evidence even when the passages cover the same topic.
3. If the question is too vague or ambiguous to answer, start your reply with "Clarification needed:" and ask one short question.
4. The passages are summaries of journalism about leaked offshore-company records. Appearing in the records, or being linked to an offshore entity, does not prove wrongdoing. Never state or imply guilt unless a passage says so, and distinguish allegations, official proceedings and final legal outcomes.
5. Passages have dates, and figures or legal statuses can change over time. If passages give different figures or statuses at different dates, report each one with its date.
6. Be concise: one short paragraph or a few bullet points.
7. Cite only the single passage that states each fact, and do not add details that are not in the passages."""

CITATION = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]", re.I)

def build_messages(query, hits):
    passages = []
    for h in hits:
        header = f"[S{h['rank']}] {h['title']} (document {h['doc_id']}, reference date {h['date']})"
        passages.append(f"{header}\n{h['text']}")
    user = "Passages:\n\n" + "\n\n".join(passages) + f"\n\nQuestion: {query}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def call_llm(messages):
    """One request to Gemini's OpenAI-compatible endpoint, retried on rate limits."""
    if not config.LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY is not set. In PowerShell run: $env:LLM_API_KEY = 'your_key'")

    url = config.LLM_BASE_URL.rstrip("/") + "/chat/completions"
    payload = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "max_tokens": config.LLM_MAX_TOKENS,
        "temperature": config.LLM_TEMPERATURE,
    }
    if config.LLM_REASONING_EFFORT:
        payload["reasoning_effort"] = config.LLM_REASONING_EFFORT

    last_error = "unknown error"
    for attempt in range(config.LLM_RETRIES):
        retry = True
        try:
            response = requests.post(
                url, headers={"Authorization": f"Bearer {config.LLM_API_KEY}"}, json=payload, timeout=90
            )
        except requests.exceptions.RequestException as e:
            last_error = f"network error: {e}"
        else:
            if response.status_code == 200:
                try:
                    content = response.json()["choices"][0]["message"].get("content")
                except (KeyError, IndexError, ValueError):
                    raise RuntimeError(f"unexpected response from Gemini: {response.text[:300]}")
                if not content or not content.strip():
                    raise RuntimeError(
                        "Gemini returned no text (a thinking model may have used all its tokens). "
                        "Try $env:LLM_MAX_TOKENS = '2048' or $env:LLM_REASONING_EFFORT = 'low'."
                    )
                return content.strip()
            last_error = f"HTTP {response.status_code}: {response.text[:300]}"
            retry = response.status_code in (429, 500, 502, 503, 504)
        if not retry:
            break
        if attempt < config.LLM_RETRIES - 1:
            time.sleep(2 * (2 ** attempt))
    raise RuntimeError(f"LLM request failed: {last_error}")


def check_citations(answer, n_passages):
    """Keep only citations that point to a retrieved passage.
    Returns (cleaned answer, valid passage numbers in order, invalid numbers)."""
    cited, invalid = [], []

    def fix(match):
        numbers = [int(n) for n in re.findall(r"\d+", match.group(1))]
        good = []
        for n in numbers:
            if 1 <= n <= n_passages:
                good.append(n)
                if n not in cited:
                    cited.append(n)
            elif n not in invalid:
                invalid.append(n)
        return "[" + ", ".join(f"S{n}" for n in good) + "]" if good else ""

    cleaned = CITATION.sub(fix, answer)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    return cleaned.strip(), cited, invalid


def _starts_with(text, phrase):
    return re.sub(r"^[\s*_#>`]+", "", text).lower().startswith(phrase)


def answer_question(query, retriever, k=None, mode=None):
    query = query.strip()
    if not query:
        raise ValueError("The question is empty.")

    hits = retriever.search(query, k, mode)
    strength, top_score = evidence_strength(hits)
    result = {
        "query": query, "hits": hits, "strength": strength, "top_score": top_score,
        "answer": "", "abstained": False, "clarification": False,
        "cited": [], "invalid_citations": [], "warning": None, "llm_called": False,
    }

    if not hits or top_score < config.ABSTAIN_BELOW:
        result["answer"] = ("Insufficient evidence: no passage in the corpus is similar enough "
                            "to this question to answer it.")
        result["abstained"] = True
        return result

    raw = call_llm(build_messages(query, hits))
    cleaned, cited, invalid = check_citations(raw, len(hits))
    result.update(answer=cleaned, cited=cited, invalid_citations=invalid, llm_called=True)
    result["abstained"] = _starts_with(cleaned, "insufficient evidence")
    result["clarification"] = _starts_with(cleaned, "clarification needed")

    if invalid:
        result["warning"] = (f"Removed {len(invalid)} citation(s) that did not match any retrieved "
                             f"passage: {', '.join('S' + str(n) for n in invalid)}.")
    if not (result["abstained"] or result["clarification"]) and not cited:
        extra = "The answer contains no valid citations, so treat it with caution."
        result["warning"] = f"{result['warning']} {extra}" if result["warning"] else extra
    return result