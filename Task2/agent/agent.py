"""Gemini tool-calling loop for multi-hop document investigations."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

import config
from agent.prompts import SYSTEM_PROMPT
from agent.tools import InvestigationTools, serialise_tool_result, tool_definitions


class InvestigationAgent:
    def __init__(self, tools: InvestigationTools, client: OpenAI | None = None) -> None:
        if client is None:
            if not config.GEMINI_API_KEY:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add it to Task2/.env or set it in your environment."
                )
            client = OpenAI(
                api_key=config.GEMINI_API_KEY,
                base_url=config.GEMINI_BASE_URL,
                timeout=config.GEMINI_TIMEOUT,
                max_retries=0,
            )

        self.client = client
        self.tools = tools
        self.model = config.GEMINI_MODEL
        self.fallback_model = config.GEMINI_FALLBACK_MODEL

    @staticmethod
    def _parse_arguments(raw_arguments: str) -> dict[str, Any]:
        try:
            parsed = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"The model returned invalid tool arguments: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must decode to a JSON object.")
        return parsed

    def _request(self, messages: list[dict[str, Any]], allow_tools: bool = True):
        request: dict[str, Any] = {
            "messages": messages,
            "temperature": config.GEMINI_TEMPERATURE,
            "max_tokens": config.GEMINI_MAX_TOKENS,
        }
        if allow_tools:
            request["tools"] = tool_definitions()
            request["tool_choice"] = "auto"
        else:
            request["tool_choice"] = "none"

        # Keep the primary model first; only use the fallback after transient
        # service/capacity failures or if the primary model is not found.
        models = [self.model]
        if self.fallback_model and self.fallback_model not in models:
            models.append(self.fallback_model)

        attempts = max(1, int(config.GEMINI_RETRIES))
        retryable_statuses = {408, 429, 500, 502, 503, 504}
        failures: list[str] = []

        for model_index, model_name in enumerate(models):
            model_request = {**request, "model": model_name}
            last_error: Exception | None = None
            try_fallback_immediately = False

            if model_index > 0:
                print(
                    f"Primary model unavailable. Switching to fallback model: "
                    f"{model_name}"
                )

            for attempt in range(attempts):
                try:
                    response = self.client.chat.completions.create(**model_request)
                    if model_index > 0:
                        # Keep using the working fallback for subsequent agent turns.
                        self.model = model_name
                        print(f"Fallback model is now active: {model_name}")
                    return response

                except APIStatusError as exc:
                    last_error = exc
                    status_code = exc.status_code
                    details = exc.response.text[:1000]
                    print(f"Gemini model {model_name} returned HTTP {status_code}.")
                    print(f"Gemini error details: {details}")

                    # A 404 can mean the configured model is unavailable. Try the
                    # fallback directly; other non-retryable errors need correction.
                    if status_code == 404 and model_index + 1 < len(models):
                        failures.append(f"{model_name}: HTTP {status_code} - {details}")
                        try_fallback_immediately = True
                        break

                    if status_code not in retryable_statuses:
                        raise RuntimeError(
                            f"Gemini returned non-retryable HTTP {status_code} "
                            f"for model {model_name}: {details}"
                        ) from exc

                except (APIConnectionError, APITimeoutError) as exc:
                    last_error = exc
                    print(f"Connection/timeout error for Gemini model {model_name}: {exc}")

                if attempt + 1 < attempts:
                    delay = min(2 ** (attempt + 1), 16)
                    if isinstance(last_error, APIStatusError):
                        retry_after = last_error.response.headers.get("retry-after")
                        if retry_after:
                            try:
                                delay = max(delay, min(float(retry_after), 30))
                            except (TypeError, ValueError):
                                pass

                    print(
                        f"Retrying {model_name} in {delay} seconds "
                        f"({attempt + 2}/{attempts})..."
                    )
                    time.sleep(delay)

            if last_error is not None and not try_fallback_immediately:
                failures.append(f"{model_name}: {last_error}")

            if model_index + 1 < len(models):
                continue

        details = " | ".join(failures) if failures else "No response received."
        raise RuntimeError(
            "Gemini request failed on the primary and fallback models. "
            f"Tried: {', '.join(models)}. Details: {details}"
        ) from (last_error if 'last_error' in locals() else None)

    @staticmethod
    def _citation_ids(answer: str) -> list[str]:
        ids = re.findall(r"\[D:([^\]]+)\]", answer)
        return list(dict.fromkeys(item.strip() for item in ids if item.strip()))

    def _validate_citations(self, answer: str) -> tuple[str, list[str], list[str]]:
        citations = self._citation_ids(answer)
        known_ids = set(self.tools.citation_source_ids)
        invalid = [doc_id for doc_id in citations if doc_id not in known_ids]
        valid = [doc_id for doc_id in citations if doc_id in known_ids]

        for doc_id in invalid:
            answer = answer.replace(f"[D:{doc_id}]", "[unverified citation removed]")

        return answer, valid, invalid

    def run(self, question: str) -> dict[str, Any]:
        question = str(question or "").strip()
        if not question:
            raise ValueError("Please enter an investigation question.")
        if len(question) > config.MAX_QUERY_LENGTH:
            raise ValueError(
                f"The question exceeds the {config.MAX_QUERY_LENGTH}-character limit."
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        events: list[dict[str, Any]] = []
        tool_call_count = 0
        answer = ""
        finished = False

        for step_number in range(1, config.MAX_AGENT_STEPS + 1):
            response = self._request(messages, allow_tools=True)
            if not response.choices:
                raise RuntimeError("Gemini returned an empty response with no choices.")

            choice = response.choices[0]
            message = choice.message
            tool_calls = message.tool_calls or []

            # Preserve the complete SDK response message. Gemini may attach
            # provider-specific metadata (including thought signatures) to
            # tool-call responses. Rebuilding this as a plain dict drops that
            # metadata and causes HTTP 400 errors on the next tool round.
            messages.append(message)

            if not tool_calls:
                answer = message.content or ""
                finished = bool(answer.strip())
                break

            for call in tool_calls:
                if tool_call_count >= config.MAX_TOOL_CALLS:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": serialise_tool_result({
                            "ok": False,
                            "error": "The investigation tool-call limit has been reached. Summarise the evidence collected so far.",
                        }),
                    })
                    events.append({
                        "step": step_number,
                        "tool": call.function.name,
                        "ok": False,
                        "summary": "Tool-call limit reached.",
                    })
                    continue

                tool_call_count += 1
                try:
                    arguments = self._parse_arguments(call.function.arguments)
                    tool_result = self.tools.run(call.function.name, arguments)
                except ValueError as exc:
                    tool_result = {"ok": False, "error": str(exc)}

                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": serialise_tool_result(tool_result),
                })
                events.append({
                    "step": step_number,
                    "tool": call.function.name,
                    "ok": bool(tool_result.get("ok")),
                    "summary": self._event_summary(tool_result),
                })

            if tool_call_count >= config.MAX_TOOL_CALLS:
                break

        if not finished:
            messages.append({
                "role": "user",
                "content": (
                    "The investigation step or tool-call limit has been reached. "
                    "Provide your best concise answer using only the evidence already "
                    "returned by tools. State clearly what remains unverified. Do not "
                    "request further tools."
                ),
            })
            final_response = self._request(messages, allow_tools=False)
            if final_response.choices:
                answer = final_response.choices[0].message.content or ""

        if not answer.strip():
            answer = (
                "Insufficient evidence: the investigation ended without a usable final "
                "answer. Review the investigation log and try a more focused question."
            )

        answer, citations, invalid_citations = self._validate_citations(answer)
        warning = None
        if invalid_citations:
            warning = "One or more citations referenced documents that were not returned by the investigation tools; those citations were flagged."
        elif not citations and not answer.casefold().startswith("insufficient evidence"):
            warning = "The final answer contains no document citations. Check its factual claims against the investigation evidence."

        return {
            "question": question,
            "answer": answer,
            "steps": max((event["step"] for event in events), default=0),
            "tool_calls": tool_call_count,
            "events": events,
            "citations": citations,
            "invalid_citations": invalid_citations,
            "finished_normally": finished,
            "warning": warning,
        }

    @staticmethod
    def _event_summary(result: dict[str, Any]) -> str:
        if not result.get("ok"):
            return str(result.get("error", "Tool failed"))[:240]
        payload = result.get("result", {})
        if "result_count" in payload:
            return f"Retrieved {payload['result_count']} passages."
        if "doc_id" in payload and "text" in payload:
            return f"Read source document {payload['doc_id']}."
        if "relationship_count" in payload:
            return f"Found {payload['relationship_count']} recorded relationships."
        if "path_count" in payload:
            return f"Found {payload['path_count']} recorded paths."
        if "stored" in payload:
            return "Relationship stored with source evidence." if payload["stored"] else "Relationship already existed."
        return "Tool completed."
