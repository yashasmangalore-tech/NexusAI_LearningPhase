"""Gemini tool-calling loop for multi-hop document investigations."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

import config
from agent.prompts import SYSTEM_PROMPT
from agent.tools import (
    InvestigationTools,
    serialise_tool_result,
    shorten_result_for_history,
    tool_definitions,
)


class InvestigationAgent:
    def __init__(self, tools: InvestigationTools, client: OpenAI | None = None) -> None:
        if client is None:
            if not config.GEMINI_API_KEY:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add it to the project .env or set it in your environment."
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

    def _request(self, messages: list[Any], allow_tools: bool = True):
        request: dict[str, Any] = {
            "messages": messages,
            "temperature": config.GEMINI_TEMPERATURE,
            "max_tokens": config.GEMINI_MAX_TOKENS,
        }
        if allow_tools:
            request["tools"] = tool_definitions(self.tools.expose_graph_queries())
            request["tool_choice"] = "auto"
        else:
            request["tool_choice"] = "none"

        # Try the configured model first, then its fallback after transient
        # failures or when the primary model is unavailable (HTTP 404).
        models = [self.model]
        if self.fallback_model and self.fallback_model not in models:
            models.append(self.fallback_model)

        attempts = max(1, int(config.GEMINI_RETRIES))
        retryable_statuses = {408, 429, 500, 502, 503, 504}
        failures: list[str] = []

        for model_index, model_name in enumerate(models):
            model_request = {**request, "model": model_name}
            last_error: Exception | None = None
            switch_to_fallback = False

            if model_index > 0:
                print(f"Switching to fallback Gemini model: {model_name}")

            for attempt in range(attempts):
                try:
                    response = self.client.chat.completions.create(**model_request)
                    if model_index > 0:
                        self.model = model_name
                        print(f"Fallback model is now active: {model_name}")
                    return response

                except APIStatusError as exc:
                    last_error = exc
                    status_code = exc.status_code
                    try:
                        details = exc.response.text[:1000]
                    except Exception:
                        details = str(exc)[:1000]

                    print(f"Gemini model {model_name} returned HTTP {status_code}.")
                    print(f"Gemini error details: {details}")

                    if status_code == 404 and model_index + 1 < len(models):
                        failures.append(f"{model_name}: HTTP {status_code} - {details}")
                        switch_to_fallback = True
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

            if last_error is not None and not switch_to_fallback:
                failures.append(f"{model_name}: {last_error}")

        details = " | ".join(failures) if failures else "No response received."
        raise RuntimeError(
            "Gemini request failed on the primary and fallback models. "
            f"Tried: {', '.join(models)}. Details: {details}"
        )

    def _compact_history(self, tool_refs: list[dict[str, Any]], protect: int) -> None:
        """Shorten older tool responses already seen by Gemini.

        The latest `protect` responses are left untouched because the model has
        not seen them yet. Tool-call IDs and assistant response messages are never
        changed; only the content of old tool-result messages is shortened.
        """
        seen_count = max(0, len(tool_refs) - protect)
        compactable_count = max(0, seen_count - config.HISTORY_KEEP_FULL_RESULTS)

        for ref in tool_refs[:compactable_count]:
            if ref.get("compacted"):
                continue

            shortened = shorten_result_for_history(ref["name"], ref["result"])
            if shortened is None:
                continue

            ref["message"]["content"] = serialise_tool_result(shortened)
            ref["compacted"] = True
            call_id = ref.get("call_id")
            if call_id:
                # Let a later repeated search return the full passage again.
                self.tools.release_call(call_id)

    @staticmethod
    def _citation_ids(answer: str) -> list[str]:
        ids = re.findall(r"\[\s*D:\s*([A-Za-z0-9_.-]+)\s*\]", answer)
        return list(dict.fromkeys(item.strip() for item in ids if item.strip()))

    def _validate_citations(self, answer: str) -> tuple[str, list[str], list[str]]:
        known_ids = {str(item) for item in self.tools.citation_source_ids}

        # Accept document IDs that the model formats as inline code or [doc_id].
        for doc_id in sorted(known_ids, key=len, reverse=True):
            escaped_id = re.escape(doc_id)
            answer = re.sub(
                rf"\[\s*`?{escaped_id}`?\s*\]",
                f"[D:{doc_id}]",
                answer,
            )
            answer = re.sub(
                rf"(?<![A-Za-z0-9_:/])`{escaped_id}`(?![A-Za-z0-9_])",
                f"[D:{doc_id}]",
                answer,
            )
            answer = re.sub(
                rf"(?<![A-Za-z0-9_:/`]){escaped_id}(?![A-Za-z0-9_])",
                f"[D:{doc_id}]",
                answer,
            )

        citations = self._citation_ids(answer)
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

        messages: list[Any] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        events: list[dict[str, Any]] = []
        tool_refs: list[dict[str, Any]] = []
        tool_call_count = 0
        answer = ""
        finished = False

        for step_number in range(1, config.MAX_AGENT_STEPS + 1):
            response = self._request(messages, allow_tools=True)
            if not response.choices:
                raise RuntimeError("Gemini returned an empty response with no choices.")

            message = response.choices[0].message
            tool_calls = message.tool_calls or []

            # IMPORTANT: preserve the complete SDK message. Gemini may attach
            # provider-specific thought_signature metadata to tool-call responses.
            # Rebuilding this as a plain dict can cause HTTP 400 on the next turn.
            messages.append(message)

            if not tool_calls:
                answer = message.content or ""
                finished = bool(answer.strip())
                break

            new_tool_refs: list[dict[str, Any]] = []

            for call in tool_calls:
                if tool_call_count >= config.MAX_TOOL_CALLS:
                    tool_result = {
                        "ok": False,
                        "error": (
                            "The investigation tool-call limit has been reached. "
                            "Summarise the evidence collected so far."
                        ),
                    }
                else:
                    tool_call_count += 1
                    try:
                        arguments = self._parse_arguments(call.function.arguments)
                        # Pass the call ID so the tool layer can release only the
                        # passages belonging to a result that is later compacted.
                        tool_result = self.tools.run(
                            call.function.name,
                            arguments,
                            call_id=call.id,
                        )
                    except ValueError as exc:
                        tool_result = {"ok": False, "error": str(exc)}

                tool_message = {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": serialise_tool_result(tool_result),
                }
                messages.append(tool_message)

                if tool_call_count <= config.MAX_TOOL_CALLS and tool_result.get("ok"):
                    ref = {
                        "name": call.function.name,
                        "result": tool_result,
                        "message": tool_message,
                        "call_id": call.id,
                        "compacted": False,
                    }
                    tool_refs.append(ref)
                    new_tool_refs.append(ref)

                events.append({
                    "step": step_number,
                    "tool": call.function.name,
                    "ok": bool(tool_result.get("ok")),
                    "summary": self._event_summary(tool_result),
                })

            if config.HISTORY_COMPACTION:
                self._compact_history(tool_refs, protect=len(new_tool_refs))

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
            warning = (
                "One or more citations referenced documents that were not returned by "
                "the investigation tools; those citations were flagged."
            )
        elif not citations and not answer.casefold().startswith("insufficient evidence"):
            warning = (
                "The final answer contains no document citations. Check its factual "
                "claims against the investigation evidence."
            )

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
            if "part" in payload:
                return (
                    f"Read part {payload['part']} of {payload.get('total_parts', '?')} "
                    f"from source document {payload['doc_id']}."
                )
            return f"Read source document {payload['doc_id']}."
        if "relationship_count" in payload:
            return f"Found {payload['relationship_count']} recorded relationships."
        if "path_count" in payload:
            return f"Found {payload['path_count']} recorded paths."
        if "stored" in payload:
            return (
                "Relationship stored with source evidence."
                if payload["stored"]
                else "Relationship already existed."
            )
        return "Tool completed."
