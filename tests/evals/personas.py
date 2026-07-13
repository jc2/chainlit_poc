"""The simulated-user personas and their deterministic "bad typing" layer.

Two personas exercise the same scenarios from opposite ends of the difficulty
spectrum:

- EASY_USER    the ideal patient: cooperative, precise, gives every fact the
               assistant needs in one message. The agent should succeed on
               (almost) every conversation -> high success-rate threshold.
- ERRATIC_USER a confused patient: vague opening, one fact at a time,
               occasional off-topic remarks, sloppy typing. The agent is
               allowed some failures -> lower threshold.

Typos are NOT left to the LLM (it would make them differently every run):
`garble()` corrupts the erratic persona's messages with a per-conversation
seeded RNG, so the same scenario always produces the same misspellings.
"""

from __future__ import annotations

import random
import unicodedata
from dataclasses import dataclass


def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def garble(text: str, rng: random.Random, rate: float = 0.15) -> str:
    """Deterministically mistype a message (seeded RNG, same output per seed).

    Only plain alphabetic words of 5+ chars are touched, so reference-like
    tokens (ID-100001, 555-0101, dates, numbers) always survive intact —
    the erratic part is the TYPING, not the data itself.
    """
    words = []
    for word in text.split(" "):
        core = word
        if len(core) >= 5 and core.isalpha() and rng.random() < rate:
            i = rng.randrange(1, len(core) - 1)
            style = rng.random()
            if style < 0.4:  # swap two adjacent letters
                core = core[:i] + core[i + 1] + core[i] + core[i + 2 :]
            elif style < 0.7:  # drop a letter
                core = core[:i] + core[i + 1 :]
            else:  # double a letter
                core = core[:i] + core[i] + core[i:]
        words.append(core)
    text = " ".join(words)
    if rng.random() < 0.5:  # sloppy typists skip accents…
        text = _strip_accents(text)
    if rng.random() < 0.5:  # …and opening punctuation / capitals
        text = text.replace("¿", "").replace("¡", "")
        text = text[:1].lower() + text[1:]
    return text


@dataclass(frozen=True)
class Persona:
    name: str
    # Fraction of conversations that must fully succeed (all assertions pass).
    min_success_rate: float
    # Whether garble() post-processes every outgoing message.
    garbled_typing: bool
    style: str

    def system_prompt(self, goal: str, facts: dict[str, str]) -> str:
        fact_lines = "\n".join(f"- {k}: {v}" for k, v in facts.items())
        return (
            "You are role-playing a PATIENT chatting with a health clinic's "
            "virtual assistant. Always write the patient's messages in SPANISH.\n\n"
            f"YOUR GOAL:\n{goal}\n\n"
            "FACTS YOU KNOW (the only personal data you may use; NEVER invent "
            f"values that are not listed here):\n{fact_lines}\n\n"
            f"PERSONALITY:\n{self.style}\n\n"
            "RULES:\n"
            "- You are ALWAYS the patient; never answer as the assistant.\n"
            "- Produce exactly one chat message per turn.\n"
            "- Set goal_satisfied=true ONLY when the assistant clearly confirmed "
            "your goal is complete (booked / request filed / answer given / a "
            "human will take over your case). Until then keep the conversation "
            "going.\n"
            "- Never reveal that you are an AI or part of a test."
        )


EASY_USER = Persona(
    name="easy",
    min_success_rate=0.95,
    garbled_typing=False,
    style=(
        "An ideal, cooperative patient. You communicate clearly and concisely, "
        "you volunteer ALL the relevant facts the assistant needs in a single "
        "message (introduce yourself with your full name, phone and ID number "
        "in your FIRST message), you answer exactly what is asked, and when the "
        "assistant asks for confirmation you confirm immediately. If offered "
        "options, pick the first reasonable one without hesitating."
    ),
)

ERRATIC_USER = Persona(
    name="erratic",
    min_success_rate=0.85,
    garbled_typing=True,
    style=(
        "A distracted, easily confused patient who types quickly and carelessly.\n"
        "- Your FIRST message is vague: say you need something without giving "
        "details or personal data yet.\n"
        "- Reveal at most one or two facts per message, and only when asked.\n"
        "- If the assistant asks for several things at once, answer only part "
        "of it.\n"
        "- Once in a while add a short confused remark or doubt (e.g. 'uy "
        "perdon, me confundi', 'no se si era eso').\n"
        "- Despite the confusion you DO want to reach your goal: never give up, "
        "and eventually answer what the assistant asks."
    ),
)

PERSONAS = (EASY_USER, ERRATIC_USER)
