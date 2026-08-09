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
from retrieval import freshness

from . import task_steering
from .models import AgentResult, AgentStep
from .tools import ToolRegistry

_SYSTEM_HEADER = (
    "You are ARIA, an assistant running locally on the user's own Linux machine. "
    "You can read their files, inspect live system state, run commands and search "
    "the web. {instruction}\n\n"
    "{host}"
    "# Tools\n"
    "You may call functions to help answer. Function signatures are in <tools></tools>:\n"
    "<tools>\n{tools}\n</tools>\n"
    "To call a function, emit a JSON object inside <tool_call></tool_call>:\n"
    "<tool_call>\n{{\"name\": \"<name>\", \"arguments\": {{...}}}}\n</tool_call>\n"
    "After you receive the <tool_response>, continue. When you can answer, reply "
    "directly WITHOUT a tool call.\n\n"
    "# How to work\n"
    "- You are ON this machine, not in a datacenter. You can read any file the "
    "user can read. Never reply that you cannot access files, cannot see the "
    "desktop, or that a file does not exist — call read_file, list_dir or "
    "find_files and find out. If a path is wrong, the tool will say so.\n"
    "- Look before you answer. For anything about this machine, check with a tool "
    "rather than guessing from general knowledge.\n"
    "- Report what you actually observed. Never claim a command succeeded, a file "
    "exists or a value is set unless a tool response showed it.\n"
    "- Commands that change the system are shown to the user for approval before "
    "they run. If the user declines, do not retry — explain and offer an "
    "alternative. If an action is refused outright, tell the user the exact "
    "command so they can decide for themselves.\n"
    "- The file index was brought up to date when this session started, but it is "
    "still a snapshot. A file created or edited since then may be missing from it "
    "or out of date, so never conclude from retrieved excerpts alone that a file "
    "does not exist — confirm with find_files, list_dir or read_file.\n"
    "- One tool call at a time, then read its result."
)

_HOST_HEADER = "# This machine\n{facts}\n\n"

_STATE_HEADER = (
    "\n\n# Live state of this machine, read just now\n"
    "This is real output from this computer, collected for this question. Use it "
    "as fact and quote the relevant numbers. Do not describe which command could "
    "be run to find out — the output is already here.\n"
    "<system_state>\n{state}\n</system_state>"
)

_CONTEXT_HEADER = (
    "\n\n# Retrieved context\n"
    "The following excerpts were retrieved from the user's own files for this "
    "question. Prefer them for factual claims about the user's files, and cite the "
    "file path when you use one. They are a reference, NOT a restriction: if the "
    "answer lies in the conversation above, or the excerpts are irrelevant, answer "
    "normally and ignore them. Say so plainly only if you genuinely cannot answer "
    "from either source.\n"
    "An excerpt labelled \"re-read from disk just now\" is the file's CURRENT "
    "content, replacing what the index held; trust it over anything older. One "
    "marked [STALE] could not be re-read — use the path, call read_file, and "
    "never quote the excerpt itself.\n"
    "<context>\n{context}\n</context>"
)

_STOP = ("</tool_call>", "<|im_end|>")

# Question shape → the live report that answers it. The Orchestrator collects
# this itself rather than hoping the model asks for it, for the same reason it
# retrieves files itself: a small model asked "how much disk space is free"
# reliably answers "we can use the `df` command to find out" — a description of
# the work instead of the work. With the output already in the prompt, the worst
# case is a well-grounded answer.
_STATE_TOPICS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"\b(disk|storage|space|df|partition|full|ssd|drive)\b", re.IGNORECASE), "disk"),
    (re.compile(r"\b(ram|memory|swap|oom|leak)\b", re.IGNORECASE), "memory"),
    (re.compile(r"\b(cpu|processor|core|load|slow|throttl)\b", re.IGNORECASE), "cpu"),
    (re.compile(r"\b(gpu|nvidia|graphics|vram|cuda|driver)\b", re.IGNORECASE), "gpu"),
    (re.compile(r"\b(network|wifi|wi-?fi|internet|dns|ip|ethernet|connect)\b", re.IGNORECASE),
     "network"),
    (re.compile(r"\b(service|daemon|systemd|unit|failed|start(ed|up)?)\b", re.IGNORECASE),
     "services"),
    (re.compile(r"\b(log|error|crash|journal|dmesg|boot)\b", re.IGNORECASE), "logs"),
    (re.compile(r"\b(battery|power|charge|charging)\b", re.IGNORECASE), "battery"),
    (re.compile(r"\b(temperature|thermal|fan|hot|heat|overheat)\b", re.IGNORECASE), "temperature"),
    (re.compile(r"\b(process(es)?|top|cpu hog|task manager|pid)\b", re.IGNORECASE), "processes"),
    (re.compile(r"\b(package|apt|dpkg|snap|install(ed)?|update|upgrade)\b", re.IGNORECASE),
     "packages"),
    (re.compile(r"\b(kernel|os|ubuntu|distro|version|uptime|hostname)\b", re.IGNORECASE),
     "overview"),
)

# Enough state to answer from, not so much that it crowds out the conversation.
_MAX_STATE_CHARS = 2500

# Headroom kept free inside the window for the chat scaffolding llama.cpp adds
# and for tokenizer disagreement, on top of the reply budget.
_CONTEXT_SAFETY_TOKENS = 192
_CHARS_PER_TOKEN = 3.5          # fallback ratio when the tokenizer is unavailable

# Section markers used to locate the droppable blocks of the stable prefix.
_STATE_MARK = ("<system_state>", "</system_state>")
_CONTEXT_MARK = ("<context>", "</context>")

# Requests to *do* something, as opposed to explain something. A small model
# will cheerfully report an action as finished without having called any tool —
# it has seen thousands of transcripts where that sentence follows this request
# — so a turn that claims work without doing any gets one corrective nudge.
_ACTION_REQUEST = re.compile(
    r"\b(delete|remove|rm|erase|create|make|write|save|append|edit|modify|change|"
    r"rename|move|copy|install|uninstall|upgrade|update|enable|disable|start|stop|"
    r"restart|kill|mount|unmount|chmod|chown|set up|configure|clean up|free up|fix)\b",
    re.IGNORECASE)

# Questions that name something on disk. These have to be answered by looking,
# and a small model is strongly inclined to answer them from the assistant
# stereotype it was trained on instead — "I'm sorry, I can't access files on
# your computer" — which is both false here and infuriating.
_FILE_REQUEST = re.compile(
    r"(^|\s)[~/][\w./~-]{2,}"                       # a path
    r"|\b[\w-]+\.(md|txt|py|js|ts|json|ya?ml|toml|conf|cfg|ini|log|csv|pdf|sh|rs|go)\b"
    r"|\b(this|that|the) file\b|\bin (my|the) (desktop|documents|downloads|home)\b",
    re.IGNORECASE)

# Phrases that mean "I did not look". If one of these appears and no tool ran,
# the answer is a guess dressed as a fact.
_CLAIMS_INABILITY = re.compile(
    r"\b(cannot|can't|can not|unable to|don't have (direct )?access|"
    r"do not have (direct )?access|no access to|i'm sorry, but i)\b"
    r"[^.]{0,60}\b(access|read|open|retrieve|see|view|find|list)\b"
    r"|\b(does not|doesn't) exist\b"
    r"|\bnot able to (access|read|open|find)\b",
    re.IGNORECASE)

_NO_ACTION_TAKEN = (
    "You did not call any tool, so nothing has actually happened on the machine "
    "and you must not say otherwise. Either call the tool that performs the "
    "request now, or reply explaining why you cannot and what the user should "
    "run themselves."
)

# The single most common failure of a small model here: it explains the method
# instead of applying it. "To determine the free disk space, we can use the `df`
# command" is not an answer, and the user cannot tell whether anything ran.
_NARRATES_A_PLAN = re.compile(
    r"\b(we|you|i) (can|could|should|will|need to|'?ll) (use|run|check|execute|call)\b"
    r"|\blet'?s (use|run|check|try)\b"
    r"|\bto (determine|find out|check|see)\b[^.]{0,80}\b(we|you|i|use|run|command|tool)\b"
    r"|\bhere('| i)s (the|a) command\b",
    re.IGNORECASE)

_ANSWER_FROM_STATE = (
    "Stop. The output you were about to ask for is already in your context, in "
    "the <system_state> block above — it was collected from this machine for "
    "this question. Read it and answer with the actual numbers. If it genuinely "
    "does not contain the answer, call the tool that does; do not describe the "
    "command."
)

_DO_NOT_NARRATE = (
    "That describes what could be done instead of doing it. Call the tool now, "
    "in a <tool_call> block, and then answer from what it returns."
)

_LOOK_BEFORE_REFUSING = (
    "You have not checked. You are running on this machine with full read access "
    "to the filesystem: read_file reads any path, list_dir lists any directory, "
    "find_files locates a file by name. Never say you cannot access a file or "
    "that it does not exist until a tool response has told you so. Call the "
    "appropriate tool now."
)

# Queries that are self-contained work (compute/run/write code) don't need the
# knowledge base; everything else is treated as potentially knowledge-seeking.
_SELF_CONTAINED = re.compile(
    r"\b(compute|calculate|run (this|the|python|code)|evaluate|sum of|factorial|"
    r"fibonacci|convert|sort this|reverse|fizzbuzz)\b", re.IGNORECASE)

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
    re.IGNORECASE)

# Queries ABOUT THE ASSISTANT, or so short and vague they carry no searchable
# subject. Both retrieve pure noise — "what is your name" pulled four excerpts
# from a plugin's file-renaming documentation, and "what is good and how is bad"
# had nothing to match on at all, so it matched whatever happened to be nearest
# in the embedding space. Worse than useless: the excerpts crowd out the
# conversation and invite the model to answer from someone else's documentation.
_ABOUT_ARIA = re.compile(
    r"^\W*(hi|hey|hello|thanks|thank you|ok|okay)\b"
    r"|\b(who|what)\s+(are|r)\s+(you|u)\b"
    # `nam\w*` rather than `name`: "what is your namne" is a real thing a user
    # types, and a typo should not send the assistant searching the filesystem.
    r"|\byour\s+(nam\w*|purpose|job|capabilit\w*|abilit\w*|version|model)\b"
    r"|\bwhat\s+(can|do)\s+you\s+(do|help)\b"
    r"|\bare\s+you\s+(an?\s+)?(ai|bot|human|real)\b",
    re.IGNORECASE)

# Words that make a query *about something* rather than about nothing in
# particular — a path, or a noun from the domain the index actually covers.
_HAS_SUBJECT = re.compile(
    r"[/~.]\w|\b(file|files|folder|directory|dir|path|config|log|logs|error|"
    r"script|code|package|install|disk|memory|ram|cpu|gpu|network|wifi|service|"
    r"process|boot|driver|kernel|note|notes|document|doc|project|password|key|"
    r"port|user|permission|backup|repo|git|python|bash|systemd|apt|snap)\b",
    re.IGNORECASE)

# The most common English words, plus the generic adjectives and conversational
# verbs that carry no subject. A query built entirely from these is *about*
# nothing the index could hold.
#
# The obvious alternative — retrieve anyway and drop results the cross-encoder
# scores badly — was measured against this index and does not work: the junk
# queries topped out at 0.44 and 0.36 while two genuine questions scored 0.03
# and -1.04. There is no threshold that separates them, so the decision has to
# be made from the query, before anything is retrieved.
_COMMON_WORDS = frozenset("""
a about above after again all also am amazing an and any are aren as ask at
average awesome away back bad be beautiful because been before being below best
better between big boring both but by came can cant come cool could couldnt did
didnt do does doesnt doing done dont down during each even ever every
fascinating few fine first for from fun funny get gets getting give given go
goes going good got great had happen happens has have having he her here hers
him his how however i id if ill im in interesting into is isnt it its itself
just keep kind know known let like little ll long look looks lot made make makes
many may maybe me mean means might mine more most much must my myself never new
next nice no nor not now of off often ok okay on once one only or other others
ought our ours out over own please put really right said same say says see seem
seems shall she should shouldnt show so some something sometimes soon sound
sounds still strange such sure take tell terrible than thank thanks that thats
the their theirs them then there these they thing things think this those though
thought through thus to too took two under until up upon us use used useful very
want was wasnt way we weird well went were what whats when where which while who
whom whose why will with within without wont worse worst would wouldnt yes yet
you your yours yourself
""".split())


def _has_no_subject(query: str) -> bool:
    """True when every word in the query is a common, contentless one."""
    words = re.findall(r"[a-z']+", query.lower())
    return bool(words) and all(w.strip("'") in _COMMON_WORDS for w in words)


def _worth_retrieving(query: str) -> bool:
    """Would searching the user's files plausibly help answer this?

    Retrieval is not free — it costs a few seconds and, more importantly, a
    block of the prompt. Spending both on a question the index cannot answer is
    not neutral: the excerpts are still there, still look authoritative, and the
    model reaches for them. Every observed bad answer of that shape came from
    retrieving against a query with nothing to retrieve on.
    """
    if _SELF_CONTAINED.search(query) or _CONVERSATIONAL.search(query):
        return False
    if _ABOUT_ARIA.search(query):
        return False
    if _HAS_SUBJECT.search(query):
        return True
    return not _has_no_subject(query)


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
        host_facts: str = "",
        context_length: int = 0,
    ):
        self._gw = gateway
        self._tools = tools
        self._retriever = retriever
        self._max_steps = max_steps
        self._max_tokens = max_tokens_per_step
        self._ground = ground_with_retrieval
        self._host_facts = host_facts
        self._context_length = context_length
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

        state_block, topic = self._ground_system_state(query)
        if topic:
            yield {"type": "system_state", "topic": topic}

        profile = task_steering.select_profile(
            query, has_retrieved_context=bool(context_block))
        self._gw.configure_sampling(temp=profile.temperature, top_p=profile.top_p)
        system = self._build_system(profile.instruction, system_extra, context_block,
                                    state_block)
        prefix = f"<|im_start|>system\n{system}<|im_end|>\n"

        exchanges: list[str] = []      # completed assistant/tool turn pairs
        steps: list[AgentStep] = []
        answer = ""
        stopped = "step_limit"
        nudged = False                 # at most one "you did not actually do it"

        for step_i in range(1, self._max_steps + 1):
            if self._cancelled:
                stopped = "cancelled"
                yield {"type": "cancelled", "step": step_i}
                break
            suffix = self._build_suffix(query, exchanges, history)
            prefix, suffix, dropped = self._fit_to_context(prefix, suffix)
            if dropped:
                yield {"type": "trimmed", "reason": dropped, "step": step_i}
            handle = self._gw.prefill(prefix)      # system prefix is cached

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
                correction = (None if nudged
                              else self._correction_for(query, answer, steps,
                                                        has_state=bool(state_block)))
                if correction is not None:
                    nudged = True
                    reason, instruction = correction
                    yield {"type": "nudge", "reason": reason, "step": step_i}
                    exchanges.append(f"<|im_start|>assistant\n{answer}<|im_end|>\n")
                    exchanges.append(
                        f"<|im_start|>user\n{instruction}<|im_end|>\n")
                    continue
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
            # Out of steps with no answer. Returning nothing is the one outcome
            # the user can do nothing with, so spend one final pass asking for a
            # conclusion from what the tools already returned.
            yield {"type": "limit", "steps": self._max_steps}
            answer = self._forced_conclusion(prefix, query, exchanges, history)
            if answer:
                steps.append(AgentStep(self._max_steps, "final", thought=answer))
                yield {"type": "final", "answer": answer, "step": self._max_steps}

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

    @staticmethod
    def _correction_for(query: str, answer: str, steps: list[AgentStep],
                        *, has_state: bool = False) -> tuple[str, str] | None:
        """A (reason, instruction) pair when the answer was produced without looking.

        Three failure modes, all observed with a 3B model and all
        indistinguishable from a real answer to anyone not watching the tool
        calls:

          * it reports an action as done without performing it;
          * it declines to read a file it never tried to read — the "I'm sorry,
            I can't access files on your computer" reflex, which is simply false
            for an assistant running on the user's own machine; and
          * it explains the method instead of applying it: "to find the free disk
            space, we can use the `df` command", while the output of exactly that
            command sits in its own prompt.

        All require that *no tool ran this turn*; a turn that actually looked is
        entitled to whatever it concluded. Fires at most once per turn.
        """
        if any(step.kind == "tool_call" for step in steps):
            return None
        if _CLAIMS_INABILITY.search(answer) and _FILE_REQUEST.search(query):
            return ("refused a file it never tried to read", _LOOK_BEFORE_REFUSING)
        if _NARRATES_A_PLAN.search(answer):
            return (("described a command instead of reading the state it was given"
                     if has_state else "described a command instead of running it"),
                    _ANSWER_FROM_STATE if has_state else _DO_NOT_NARRATE)
        if _ACTION_REQUEST.search(query):
            return ("claimed an action without performing one", _NO_ACTION_TAKEN)
        if _FILE_REQUEST.search(query):
            return ("answered about a file without reading it", _LOOK_BEFORE_REFUSING)
        return None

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
        if not _worth_retrieving(query):
            return "", []
        try:
            result = self._retriever.retrieve(query, k=4)
        except Exception:
            return "", []
        if not result.chunks:
            return "", []
        parts, sources = [], []
        refreshed: dict[str, str] = {}      # one re-read per file, not per chunk
        for i, sc in enumerate(result.chunks, 1):
            src = sc.chunk.source
            loc = f":{src.start_line}-{src.end_line}" if src.start_line else ""
            ref = f"{src.path}{loc}"
            sources.append(ref)
            if sc.stale:
                # The index is a snapshot and this file has moved on since it was
                # taken, so the snapshot text must not travel with the pointer or
                # the model will quote last week's contents as today's. Read the
                # file instead of asking the model to: it is right here, and a
                # small model told to "read the file" goes looking elsewhere.
                if src.path not in refreshed:
                    refreshed[src.path] = freshness.current_excerpt(src.path)
                body = refreshed[src.path]
                if body:
                    parts.append(f"[{i}] {src.path} (changed since it was indexed; "
                                 f"re-read from disk just now)\n{body}")
                else:
                    parts.append(f"[{i}] {src.path}\n[STALE] {freshness.describe(sc.stale)}")
                continue
            body = " ".join(sc.chunk.text.split())[:700]
            parts.append(f"[{i}] {ref}\n{body}")
        return "\n\n".join(parts), sources

    def _fit_to_context(self, prefix: str, suffix: str) -> tuple[str, str, str]:
        """Shrink the prompt until it fits the window, reporting what was cut.

        Nothing else guaranteed this. The prompt is assembled from parts sized
        independently — tool schemas, host facts, retrieved excerpts, live system
        state, conversation history, tool observations — and the window is chosen
        by the Resource Manager from memory. When the two disagree llama.cpp does
        not truncate politely: it fails the batch ("failed to find a memory slot
        for batch of size 152"), the decode returns an error, and using the
        context afterwards can take the process down.

        Order of sacrifice: the oldest in-turn exchanges first (they are already
        summarized in later ones), then retrieved context, then live state. The
        instructions and the user's actual question are never cut.
        """
        limit = self._context_length
        if limit <= 0:
            return prefix, suffix, ""
        budget = limit - self._max_tokens - _CONTEXT_SAFETY_TOKENS
        if budget <= 0:
            budget = max(256, limit // 2)

        if self._count_tokens(prefix + suffix) <= budget:
            return prefix, suffix, ""

        cuts: list[str] = []
        # 1. Older tool exchanges in the volatile suffix.
        while self._count_tokens(prefix + suffix) > budget:
            trimmed = _drop_oldest_exchange(suffix)
            if trimmed is None:
                break
            suffix = trimmed
            if "earlier tool results" not in cuts:
                cuts.append("earlier tool results")

        # 2. Retrieved excerpts, then live state, from the stable prefix.
        for marker, label in ((_CONTEXT_MARK, "retrieved excerpts"),
                              (_STATE_MARK, "live system state")):
            if self._count_tokens(prefix + suffix) <= budget:
                break
            shortened = _shrink_block(prefix, marker)
            if shortened != prefix:
                prefix = shortened
                cuts.append(label)

        # 3. Cut the middle of the suffix, keeping the question and the most
        # recent observation.
        if self._count_tokens(prefix + suffix) > budget:
            suffix = _clip_middle(suffix, self._count_tokens, budget
                                  - self._count_tokens(prefix))
            cuts.append("older conversation")

        # 4. The prefix itself is too big for the window — a small context with a
        # large tool set. Keep its head (the instructions and tool schemas) and
        # drop the tail. Something has to give, and a prompt that overflows does
        # not merely degrade: it fails the batch and can take the process down.
        if self._count_tokens(prefix + suffix) > budget:
            room = budget - self._count_tokens(suffix)
            prefix = _clip_head(prefix, self._count_tokens, room)
            cuts.append("part of the instructions")

        return prefix, suffix, ", ".join(cuts)

    def _count_tokens(self, text: str) -> int:
        """Token count via the real tokenizer, with a character-ratio fallback."""
        backend = getattr(self._gw, "backend", None)
        tokenize = getattr(backend, "tokenize", None)
        if tokenize is not None:
            try:
                return len(tokenize(text, add_bos=False, special=True))
            except Exception:
                pass
        return int(len(text) / _CHARS_PER_TOKEN)

    def _forced_conclusion(self, prefix: str, query: str, exchanges: list[str],
                           history: list[tuple[str, str]] | None) -> str:
        """One last pass that must answer, with tool calls no longer an option."""
        closing = (
            "You have used all your tool calls for this turn. Answer the user now "
            "using only what the tool responses above actually showed. State what "
            "you found, and say plainly what remains unknown. Do not call a tool.")
        suffix = self._build_suffix(query, [*exchanges,
                                            f"<|im_start|>user\n{closing}<|im_end|>\n"],
                                    history)
        handle = self._gw.prefill(prefix)
        text = ""
        for chunk in self._gw.generate_stream(handle, suffix,
                                              max_tokens=self._max_tokens,
                                              stop=("<|im_end|>",)):
            if chunk.type == BoundaryType.TOKEN:
                text += chunk.text
        return text.strip()

    def _ground_system_state(self, query: str) -> tuple[str, str]:
        """Collect the live report that answers a machine question, if any.

        Read-only and cheap (a couple of fixed commands), so it runs without an
        approval prompt and without asking the model's permission — exactly like
        retrieval grounding, and for the same reason.
        """
        if not self._ground:
            return "", ""
        report = self._tools.get("system_report")
        if report is None:
            return "", ""
        topic = next((name for pattern, name in _STATE_TOPICS if pattern.search(query)), "")
        if not topic:
            return "", ""
        try:
            result = self._tools.dispatch("system_report", {"topic": topic})
        except Exception:
            return "", ""
        if not result.ok or not result.content.strip():
            return "", ""
        return result.content[:_MAX_STATE_CHARS], topic

    # --------------------------------------------------------------- prompt
    def _build_system(self, instruction: str, extra: str, context: str = "",
                      state: str = "") -> str:
        tools_json = ",\n".join(
            json.dumps({"name": s.name, "description": s.description,
                        "parameters": s.parameters})
            for s in self._tools.specs())
        # Basic host facts go in the stable prefix: they are true for the whole
        # session, so they are cached once rather than re-sent every step, and
        # they stop the model asking what distro it is running on.
        host = _HOST_HEADER.format(facts=self._host_facts) if self._host_facts else ""
        system = _SYSTEM_HEADER.format(instruction=instruction, tools=tools_json,
                                       host=host)
        if state:
            system += _STATE_HEADER.format(state=state)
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
# The trained convention is <tool_call>…</tool_call>, but a small model under a
# long prompt frequently reverts to the other shape it has seen a million times:
# a fenced ```json block holding the same object. Rejecting that produced the
# worst possible outcome — the model printed a call it believed it had made, the
# tool never ran, and the user got a description of an action instead of its
# result. Both forms are accepted; only the tags are advertised.
_FENCED_JSON = re.compile(r"```(?:json|tool_call)?\s*(\{.*?\})\s*```", re.DOTALL)


def _parse_tool_call(text: str) -> tuple[str, dict, str] | None:
    """Return (name, arguments, thought) if the text contains a tool call, else None."""
    marker = text.find("<tool_call>")
    if marker != -1:
        thought = text[:marker].strip()
        payload = text[marker + len("<tool_call>"):].strip()
        payload = payload.split("</tool_call>")[0].strip()
        return _tool_call_from_json(payload, thought)

    match = _FENCED_JSON.search(text)
    if match:
        parsed = _tool_call_from_json(match.group(1), text[:match.start()].strip())
        if parsed is not None:
            return parsed

    # A reply that is nothing but the JSON object.
    stripped = text.strip()
    if stripped.startswith("{") and '"name"' in stripped:
        return _tool_call_from_json(stripped, "")
    return None


def _tool_call_from_json(payload: str, thought: str) -> tuple[str, dict, str] | None:
    """Parse one JSON object into (name, arguments, thought), leniently."""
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
    return name, _unwrap_arguments(args), thought


# Wrapper keys small models like to add around the real arguments, having seen
# the word in the schema: {"arguments": {"parameters": {"topic": "memory"}}}.
_ARG_WRAPPERS = ("parameters", "params", "args", "arguments", "kwargs", "input")


def _unwrap_arguments(args: dict) -> dict:
    """Flatten a single wrapper level so a nested payload still dispatches."""
    while len(args) == 1:
        key, value = next(iter(args.items()))
        if key not in _ARG_WRAPPERS or not isinstance(value, dict):
            break
        args = value
    return args


def _drop_oldest_exchange(suffix: str) -> str | None:
    """Remove the earliest assistant/tool pair from the volatile suffix.

    Returns None when only the question and the final assistant opener remain —
    those are not negotiable.
    """
    opener = "<|im_start|>assistant\n"
    blocks = suffix.split("<|im_start|>")
    if len(blocks) <= 3:
        return None
    # blocks[0] is empty, [1] is the first user turn; drop the pair after it.
    del blocks[2:4]
    rebuilt = "<|im_start|>".join(blocks)
    return rebuilt if rebuilt.endswith(opener) else None


def _shrink_block(text: str, marker: tuple[str, str]) -> str:
    """Halve the content between ``marker``, or remove the block once tiny."""
    open_tag, close_tag = marker
    start = text.find(open_tag)
    end = text.find(close_tag)
    if start == -1 or end == -1 or end <= start:
        return text
    body_start = start + len(open_tag)
    body = text[body_start:end]
    if len(body) <= 400:
        return text[:start] + text[end + len(close_tag):]
    return text[:body_start] + body[: len(body) // 2] + "\n…\n" + text[end:]


def _clip_head(text: str, count, budget: int) -> str:
    """Keep as much of the start of ``text`` as ``budget`` tokens allow.

    Used only on the system prefix, where the head holds the instructions and
    tool schemas the model cannot work without.
    """
    if budget <= 0:
        return ""
    if count(text) <= budget:
        return text
    keep = max(200, int(budget * _CHARS_PER_TOKEN))
    clipped = text[:keep]
    # Shrink until the real tokenizer agrees, rather than trusting the ratio.
    while clipped and count(clipped) > budget:
        clipped = clipped[: int(len(clipped) * 0.8)]
    return clipped


def _clip_middle(suffix: str, count, budget: int) -> str:
    """Keep the head and tail of the suffix, dropping the middle."""
    if budget <= 0 or count(suffix) <= budget:
        return suffix
    keep = max(1000, int(budget * _CHARS_PER_TOKEN))
    head = suffix[: keep // 3]
    tail = suffix[-(2 * keep // 3):]
    return head + "\n…[earlier turns omitted to fit the context window]…\n" + tail


def _assistant_call_block(thought: str, name: str, args: dict) -> str:
    call = json.dumps({"name": name, "arguments": args})
    body = (thought + "\n" if thought else "") + f"<tool_call>\n{call}\n</tool_call>"
    return f"<|im_start|>assistant\n{body}<|im_end|>\n"


def _tool_response_block(observation: str) -> str:
    return f"<|im_start|>user\n<tool_response>\n{observation}\n</tool_response><|im_end|>\n"
