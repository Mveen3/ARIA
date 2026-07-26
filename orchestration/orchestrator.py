"""Orchestrator — the bounded reason–act loop (Architecture §25).

"An asynchronous, bounded reason–act loop: the model reasons, optionally calls a
tool, observes the result, and repeats until it emits a final answer or hits the
per-turn step limit." It assembles the stable-prefix/volatile-suffix prompt that
enables Prefix-KV reuse (§18), injects tool results, dispatches tools, and parses
the streamed output for the tool-call vs final-answer boundary.

Tool-calling uses the Hermes/Qwen convention the model is trained on: a
``<tool_call>{"name": ..., "arguments": {...}}</tool_call>`` block. We stop
generation at ``</tool_call>`` so the model cannot hallucinate the observation —
the real tool runs, and its result is fed back as the next turn.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator

from inference.gateway import InferenceGateway
from inference.models import BoundaryType

from . import task_steering
from .models import AgentResult, AgentStep
from .tools import ToolRegistry

_SYSTEM_HEADER = (
    "You are ARIA, a fully on-device assistant. {instruction}\n\n"
    "# Tools\n"
    "You may call functions to help answer. Function signatures are in <tools></tools>:\n"
    "<tools>\n{tools}\n</tools>\n"
    "To call a function, emit a JSON object inside <tool_call></tool_call>:\n"
    "<tool_call>\n{{\"name\": \"<name>\", \"arguments\": {{...}}}}\n</tool_call>\n"
    "After you receive the <tool_response>, continue. When you can answer, reply "
    "directly WITHOUT a tool call. When you run code, report the ACTUAL output you "
    "observed rather than claiming it worked."
)

_CONTEXT_HEADER = (
    "\n\n# Retrieved context\n"
    "The following excerpts were retrieved from the user's own files for this "
    "question. Prefer them for factual claims about the user's files, and cite the "
    "file path when you use one. They are a reference, NOT a restriction: if the "
    "answer lies in the conversation above, or the excerpts are irrelevant, answer "
    "normally and ignore them. Say so plainly only if you genuinely cannot answer "
    "from either source.\n"
    "<context>\n{context}\n</context>"
)

_STOP = ("</tool_call>", "<|im_end|>")

# Queries that are self-contained work (compute/run/write code) don't need the
# knowledge base; everything else is treated as potentially knowledge-seeking.
_SELF_CONTAINED = re.compile(
    r"\b(compute|calculate|run (this|the|python|code)|evaluate|sum of|factorial|"
    r"fibonacci|convert|sort this|reverse|fizzbuzz)\b", re.I)

# Queries about the CONVERSATION itself. Retrieving files for these injects noise
# and, worse, invites the model to answer "not in the context" when the answer is
# sitting in the chat history. The history is already in the prompt, so grounding
# adds nothing here.
_CONVERSATIONAL = re.compile(
    # "what number did I say", "which name did i give you", "what did I ask"
    r"\b(what|which|who|whose)\b[^.?!]{0,40}?\bi\s+(just\s+)?"
    r"(said|say|told|tell|asked|ask|mentioned|gave|give|wanted)\b"
    # or a direct reference to the conversation itself
    r"|\bi\s+(just\s+)?(said|told you|asked you|mentioned)\b"
    r"|\b(repeat that|say that again|again please|as i said)\b"
    r"|\byou\s+(just\s+)?(said|told me|mentioned)\b"
    r"|\b(previous|last|earlier)\s+(answer|message|reply|question)\b",
    re.I)


class Orchestrator:
    def __init__(
        self,
        gateway: InferenceGateway,
        tools: ToolRegistry,
        *,
        retriever=None,
        max_steps: int = 6,
        max_tokens_per_step: int = 512,
        ground_with_retrieval: bool = True,
    ):
        self._gw = gateway
        self._tools = tools
        self._retriever = retriever
        self._max_steps = max_steps
        self._max_tokens = max_tokens_per_step
        self._ground = ground_with_retrieval
        self._cancelled = False

    # --------------------------------------------------------------- run
    def cancel(self) -> None:
        """Request cancellation of the in-flight turn (§27 cancel operation)."""
        self._cancelled = True
        self._gw.cancel()

    def run_stream(
        self,
        query: str,
        *,
        system_extra: str = "",
        history: list[tuple[str, str]] | None = None,
    ) -> Iterator[dict]:
        """Drive the ReAct loop, yielding events:
        {'type': 'grounding'|'token'|'tool_call'|'observation'|'final'|'limit', ...}.

        ``history`` is prior (user, assistant) turns — the Orchestrator manages
        conversation state (§25) and places it in the volatile suffix so the
        stable prefix (and its cached KV) stays untouched.
        """
        # Clear any prior turn's result immediately. Without this, a turn that
        # ends early (cancelled, client disconnected, generator not fully
        # consumed) would leave the PREVIOUS turn's answer readable, and a caller
        # would silently report it as the answer to this query.
        self._last_result = None
        self._cancelled = False
        # §9 step 3-4: decide whether external knowledge is needed, retrieve it,
        # and place it in the STABLE PREFIX (system + tool schema + context) so it
        # is reused across every step of this turn via the Prefix-KV cache (§18).
        context_block, sources = self._ground_query(query)
        if sources:
            yield {"type": "grounding", "sources": sources, "count": len(sources)}

        profile = task_steering.select_profile(
            query, has_retrieved_context=bool(context_block))
        self._gw.configure_sampling(temp=profile.temperature, top_p=profile.top_p)
        system = self._build_system(profile.instruction, system_extra, context_block)
        prefix = f"<|im_start|>system\n{system}<|im_end|>\n"

        exchanges: list[str] = []      # completed assistant/tool turn pairs
        steps: list[AgentStep] = []
        answer = ""
        stopped = "step_limit"

        for step_i in range(1, self._max_steps + 1):
            if self._cancelled:
                stopped = "cancelled"
                yield {"type": "cancelled", "step": step_i}
                break
            suffix = self._build_suffix(query, exchanges, history)
            handle = self._gw.prefill(prefix)      # system prefix is cached (§18)

            text = ""
            for chunk in self._gw.generate_stream(
                    handle, suffix, max_tokens=self._max_tokens, stop=_STOP):
                if chunk.type == BoundaryType.TOKEN:
                    text += chunk.text
                    yield {"type": "token", "text": chunk.text, "step": step_i}

            if self._cancelled:
                answer = text.strip()
                stopped = "cancelled"
                yield {"type": "cancelled", "step": step_i}
                break

            call = _parse_tool_call(text)
            if call is None:
                answer = text.strip()
                steps.append(AgentStep(step_i, "final", thought=answer))
                stopped = "final"
                yield {"type": "final", "answer": answer, "step": step_i}
                break

            name, args, thought = call
            yield {"type": "tool_call", "name": name, "args": args,
                   "thought": thought, "step": step_i}
            result = self._tools.dispatch(name, args)
            obs = result.observation()
            steps.append(AgentStep(step_i, "tool_call", thought=thought,
                                   tool_name=name, tool_args=args, observation=obs))
            yield {"type": "observation", "name": name, "text": obs,
                   "ok": result.ok, "step": step_i}
            # Record the exchange for the next step's suffix.
            exchanges.append(_assistant_call_block(thought, name, args))
            exchanges.append(_tool_response_block(obs))
        else:
            yield {"type": "limit", "steps": self._max_steps}

        self._last_result = AgentResult(
            query=query, answer=answer, steps=tuple(steps),
            stopped_reason=stopped, task_profile=profile.name)

    def run(self, query: str, *, system_extra: str = "",
            history: list[tuple[str, str]] | None = None) -> AgentResult:
        for _ in self.run_stream(query, system_extra=system_extra, history=history):
            pass
        return self.last_result

    @property
    def last_result(self) -> AgentResult:
        """Result of the most recent turn.

        Raises if the turn did not finish, rather than returning a stale answer
        from an earlier turn — front-ends must not attribute an old answer to a
        new query.
        """
        if self._last_result is None:
            raise RuntimeError(
                "No completed turn: the last run was cancelled, aborted, or its "
                "event stream was not consumed to completion.")
        return self._last_result

    _last_result: AgentResult | None = None

    # ------------------------------------------------------------- grounding
    def _ground_query(self, query: str) -> tuple[str, list[str]]:
        """Retrieve context for the query up front (§9 step 3-4).

        Returns (context_block, source_paths). A small model will often *not*
        choose to call `retrieve` on its own, so the Orchestrator makes that
        decision — which is exactly what §9 specifies — and injects the chunks
        into the stable prefix. The `retrieve` tool remains available for the
        model to dig further.
        """
        if not (self._ground and self._retriever):
            return "", []
        if _SELF_CONTAINED.search(query) or _CONVERSATIONAL.search(query):
            return "", []
        try:
            result = self._retriever.retrieve(query, k=4)
        except Exception:
            return "", []
        if not result.chunks:
            return "", []
        parts, sources = [], []
        for i, sc in enumerate(result.chunks, 1):
            src = sc.chunk.source
            loc = f":{src.start_line}-{src.end_line}" if src.start_line else ""
            ref = f"{src.path}{loc}"
            sources.append(ref)
            body = " ".join(sc.chunk.text.split())[:700]
            parts.append(f"[{i}] {ref}\n{body}")
        return "\n\n".join(parts), sources

    # --------------------------------------------------------------- prompt
    def _build_system(self, instruction: str, extra: str, context: str = "") -> str:
        tools_json = ",\n".join(
            json.dumps({"name": s.name, "description": s.description,
                        "parameters": s.parameters})
            for s in self._tools.specs())
        system = _SYSTEM_HEADER.format(instruction=instruction, tools=tools_json)
        if context:
            system += _CONTEXT_HEADER.format(context=context)
        if extra:
            system += "\n" + extra
        return system

    @staticmethod
    def _build_suffix(query: str, exchanges: list[str],
                      history: list[tuple[str, str]] | None = None) -> str:
        """Volatile suffix: prior turns, this turn's query, then the in-turn
        tool exchanges. Everything here changes per step, which is exactly why it
        is kept OUT of the cached stable prefix (§18)."""
        parts: list[str] = []
        for user, assistant in (history or []):
            parts.append(f"<|im_start|>user\n{user}<|im_end|>\n")
            parts.append(f"<|im_start|>assistant\n{assistant}<|im_end|>\n")
        parts.append(f"<|im_start|>user\n{query}<|im_end|>\n")
        parts.extend(exchanges)
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)


# ------------------------------------------------------------------ parsing
def _parse_tool_call(text: str) -> tuple[str, dict, str] | None:
    """Return (name, arguments, thought) if the text contains a tool call, else None."""
    marker = text.find("<tool_call>")
    if marker == -1:
        return None
    thought = text[:marker].strip()
    payload = text[marker + len("<tool_call>"):].strip()
    payload = payload.split("</tool_call>")[0].strip()
    # Be lenient: grab the first {...} JSON object.
    start, end = payload.find("{"), payload.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        obj = json.loads(payload[start:end + 1])
    except json.JSONDecodeError:
        return None
    name = obj.get("name")
    if not isinstance(name, str):
        return None
    args = obj.get("arguments")
    if not isinstance(args, dict):
        # Lenient: some models place arguments at the top level alongside "name".
        args = {k: v for k, v in obj.items() if k not in ("name", "arguments")}
    return name, args, thought


def _assistant_call_block(thought: str, name: str, args: dict) -> str:
    call = json.dumps({"name": name, "arguments": args})
    body = (thought + "\n" if thought else "") + f"<tool_call>\n{call}\n</tool_call>"
    return f"<|im_start|>assistant\n{body}<|im_end|>\n"


def _tool_response_block(observation: str) -> str:
    return f"<|im_start|>user\n<tool_response>\n{observation}\n</tool_response><|im_end|>\n"
