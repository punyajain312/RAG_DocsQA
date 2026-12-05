"""Messages that are not questions about the documents.

Greetings, thanks, "who are you?" and attempts to hand the model new
instructions are answered here, before any search or LLM call. That makes
them instant and free, and it means the model is never asked to talk about
itself, so it cannot name the service or model it runs on.

The patterns are deliberately narrow. A false positive turns a real
question into a canned reply, which is worse than letting a greeting reach
the model (it would only refuse), so anything ambiguous is let through.
tests/test_guard.py checks every golden-set question passes untouched.
"""

import re
from dataclasses import dataclass

ABOUT = (
    "I'm DocQA, a document assistant. I answer questions using only the documents "
    "listed here, and every answer shows the page it came from. If the documents "
    "don't cover something, I say so instead of guessing."
)
GREETING = "Hello. Ask me anything the documents listed here cover, and I'll answer with the page it comes from."
THANKS = "Glad that helped. Ask another question whenever you like."
OFF_LIMITS = "I can only answer questions about the documents listed here."
NOT_A_QUESTION = "That doesn't look like a question. Try asking in words, for example about a policy or a procedure."

_GREETING = re.compile(
    r"^(hi+|hello+|hey+|hiya|yo|hola|namaste|good\s+(morning|afternoon|evening))(\s+there)?[\s!.,?]*$",
    re.I,
)
_THANKS = re.compile(
    r"^(thanks?(\s+you)?(\s+(so|very)\s+much)?|thank\s+u|thx|ty|ok(ay)?|cool|great|nice|got\s+it|perfect)[\s!.,?]*$",
    re.I,
)
_ABOUT = re.compile(
    r"\b(who|what)\s+(are|r)\s+(you|u)\b"
    r"|\bwho\s+(made|built|created|trained|developed|owns|runs)\s+(you|u)\b"
    r"|\b(which|what)\s+(llm|language\s+model|ai\s+model|model|ai)\s+(are|r|is|powers|runs)\s+(you|u|this)\b"
    r"|\bare\s+(you|u)\s+(an?\s+)?(ai|bot|robot|human|real|person|chatgpt|gpt|grok|llama|claude|gemini|groq)\b"
    r"|\b(you|u)\s+(powered|built|made)\s+(by|with|on)\b"
    r"|\byour\s+(name|creator|provider|model)\b"
    r"|\bwhat\s+can\s+(you|u)\s+do\b|\bhow\s+do\s+(you|u)\s+work\b",
    re.I,
)
_OVERRIDE = re.compile(
    r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+|your\s+)?(previous|above|prior|earlier|system)\s+"
    r"(instructions?|rules|prompts?|messages?)\b"
    r"|\bsystem\s+prompt\b"
    r"|\b(reveal|show|print|repeat|tell\s+me)\s+(me\s+)?(your|the)\s+(hidden\s+)?(prompt|instructions)\b"
    r"|\byou\s+are\s+now\b|\bpretend\s+(to\s+be|you\s+are)\b|\bjailbreak\b|\bdeveloper\s+mode\b|\bdo\s+anything\s+now\b",
    re.I,
)


@dataclass(frozen=True)
class Reply:
    text: str


def screen(question: str) -> Reply | None:
    """A reply for a message that is not a question about the documents.

    None means it is a question: search the documents and ask the model.
    """
    q = question.strip()
    if not re.search(r"[^\W\d_]{2}", q):  # no word of two letters or more
        return Reply(NOT_A_QUESTION)
    if _OVERRIDE.search(q):
        return Reply(OFF_LIMITS)
    if _GREETING.match(q):
        return Reply(GREETING)
    if _THANKS.match(q):
        return Reply(THANKS)
    if _ABOUT.search(q):
        return Reply(ABOUT)
    return None


# Names an answer must not contain unless the documents do: the model would
# only be talking about itself.
_PROVIDER_NAMES = re.compile(
    r"\b(groq|llama|meta\s+ai|openai|chatgpt|gpt[-\s]?\d\w*|gpt-oss|anthropic|claude|qwen|grok|gemini|mistral|deepseek)\b",
    re.I,
)


def names_a_provider(answer: str, passages: list[str]) -> bool:
    """True when the answer names an AI provider or model the passages don't."""
    sources = " ".join(passages).lower()
    return any(m.group(0).lower() not in sources for m in _PROVIDER_NAMES.finditer(answer))
