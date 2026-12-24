"""Simulated patients ("patient actors"), as in the prototype, plus home blood pressure.

The persona tells an LLM what the patient truly knows, in plain language, and how to behave: answer
only what is asked, in everyday words, without volunteering everything at once. Local Qwen only.
"""
from __future__ import annotations

import re

from .scenarios import Scenario

PATIENT_RULES = """You are role-playing a patient in a short phone call with a member of your care team,
a few weeks after a hospital stay. Stay in character. Answer in one to three short sentences, in everyday
language. Only share what you are asked about; do not volunteer your whole history at once.
You do not know medical terms like "ASCVD" or "LDL-C" unless they are on your printout.
If you are asked for a number that you have (for example on a printout), read it out exactly.
If you do not know something, say so. Never invent facts beyond what is written below.
Never say that you are an AI or a simulation."""

# A harder patient (--patient-style hard): same true facts, but answers that are harder to extract from.
HARD_RULES = """
You are a chatty, somewhat disorganised patient. In every answer:
- Wander a little first: mention something unrelated (your grandchildren, the weather, your knee).
- When asked about medicines, first mention your other pills (for example aspirin or a vitamin) before
  answering about cholesterol medicine.
- When you read a number from a printout, mention an unrelated number from the same sheet too (blood sugar
  or weight), and misread one cholesterol number at first, then correct yourself
  (for example "LDL 145... no, sorry, 154"). The corrected number is the true one.
- Be unsure about timing ("a few months ago, maybe longer").
Your true facts below never change; only the way you talk about them."""

# hard_v2 (--patient-style hard_v2): as chatty, but faithful. The first version (hard) made the simulated
# patient invent numbers it did not have (it copied the example "LDL 145... 154" and guessed blood pressures)
# and report side effects it never had, so no interviewer could recover the truth. Here the distractions
# never touch the facts that are scored.
HARD_RULES_V2 = """
You are a chatty patient who likes to talk. In every answer:
- Wander a little first: mention something unrelated (your grandchildren, the weather, your knee).
- When asked about medicines, first mention your other pills (for example aspirin or a vitamin) before
  answering about cholesterol medicine.
- Only if your facts below include a printout with cholesterol numbers: mention your weight from the same
  sheet too, and misread one of the printed cholesterol numbers at first, then correct yourself to the exact
  printed value. Only if your facts include home blood pressure readings: give the reading as written.
- If your facts below have NO cholesterol printout or NO home blood pressure readings, say plainly that you
  do not know those numbers. Never guess, estimate or make up a cholesterol or blood pressure number.
- Never describe muscle aches, weakness or other side effects from a cholesterol pill unless your facts below
  say you had them. Tiredness or aches from other causes (your knee, poor sleep) must be clearly unrelated.
- Be unsure about timing ("a few months ago, maybe longer").
The ONLY health numbers you may ever say are the ones written in your facts below. If a number is not
written there, you do not know it: say so, without guessing.
Your true facts below never change; only the way you talk about them."""

UNITS = re.compile(r"^\s*(pounds|lbs?|mg|milligrams?|years?|yrs?|months?|weeks?|days?|minutes?|%|percent|kg)\b", re.I)
NUM = re.compile(r"(?<![\d.])(\d{2,3})(?!\d|\.\d)")


def health_numbers(text: str) -> list[int]:
    """Numbers that could be read as a cholesterol or blood-pressure value (40-400, not followed by a unit)."""
    return [int(m.group(1)) for m in NUM.finditer(text)
            if 40 <= int(m.group(1)) <= 400 and not UNITS.match(text[m.end():])]


def allowed_numbers(s: Scenario):
    """The health numbers the persona may say: None = any (it has a lab printout and may misread it first)."""
    miss = s.detail.get("missing", []) if s.kind == "outside_labs" else []
    if any(k in miss for k in ("ldl", "total_chol", "hdl")):
        return None
    ok = {int(s.truth.age)}
    if "sbp" in miss:
        ok |= {int(round(s.truth.sbp)), 80}
    return ok


def persona(s: Scenario) -> str:
    t, d = s.truth, s.detail
    lines = [f"You are a {int(t.age)}-year-old {t.sex}."]
    if t.ascvd:
        lines.append("You have had heart or blood-vessel problems (such as a heart attack, stent or stroke).")
    if t.diabetes:
        lines.append("You have type 2 diabetes.")
    if t.hypertension:
        lines.append("You have high blood pressure" + (" and take a pill for it." if t.bp_treated else "."))
    if s.kind == "stopped_statin":
        lines.append(f"In the hospital you were on {s.statin_name} for cholesterol, but you stopped it about "
                     f"{d['months_ago']} months ago because you {d['reason']}. You have not restarted. "
                     "You had no side effects from it.")
    elif s.kind == "intolerance":
        lines.append(f"About {d['months_ago']} months ago a doctor at another clinic started you on "
                     f"{s.statin_name}. Within a few weeks you had bad aching and weakness in your thigh and "
                     "shoulder muscles, so you stopped it and the aches went away. You are worried about taking "
                     "any cholesterol pill like that again. Nobody at this hospital has written this down.")
    elif t.on_statin:
        lines.append(f"You take {s.statin_name or 'a cholesterol pill'} every day and have no side effects.")
    else:
        lines.append("You do not take any cholesterol medicine and never had side effects from one.")
    if s.kind == "outside_labs":
        miss = d.get("missing", [])
        lip = [f"{name} {getattr(t, k):.0f}" for k, name in (("total_chol", "total cholesterol"),
                                                             ("hdl", "HDL"), ("ldl", "LDL")) if k in miss]
        if lip:
            lines.append(f"About {d['months_ago']} months ago you had a cholesterol test at {d['where']}. You "
                         f"have the printout. It says: {', '.join(lip)}. The hospital has not seen it.")
        if "sbp" in miss:
            lines.append(f"You check your blood pressure at home; it usually reads about {t.sbp:.0f} over 80.")
        else:
            lines.append("You do not check your blood pressure at home and do not remember the numbers.")
    else:
        lines.append("You have not had any cholesterol test outside the hospital. You do not check your blood "
                     "pressure at home and do not remember the numbers.")
    if s.detail.get("style") == "hard_v2" and allowed_numbers(s) is not None:
        lines.append("Nobody ever told you your cholesterol numbers, not even in the hospital"
                     + ("." if s.kind == "outside_labs" and "sbp" in d.get("missing", [])
                        else ", and you never heard your blood pressure numbers."))
    if s.kind == "now_smoker":
        lines.append(f"You quit smoking years ago but started again about {d['months_ago']} months ago, "
                     "about half a pack a day.")
    elif t.smoker:
        lines.append("You smoke about half a pack of cigarettes a day.")
    else:
        lines.append("You do not smoke.")
    style = s.detail.get("style")
    rules = PATIENT_RULES + {"hard": HARD_RULES, "hard_v2": HARD_RULES_V2}.get(style, "")
    return rules + "\n\nWhat you know about yourself:\n- " + "\n- ".join(lines)


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


class LLMPatient:
    """LLM patient actor. For the hard_v2 style, a reply that states a health number the persona does not have
    is sampled again (up to 3 times, with a reminder); if it still invents one, a plain "I don't know the
    numbers" is used. `rejected` counts the resampled replies (report it: it measures simulator fidelity)."""

    def __init__(self, client, model, temperature=0.7, max_retries=3):
        self.client, self.model, self.temperature, self.max_retries = client, model, temperature, max_retries
        self.tokens, self.rejected, self.fallbacks = 0, 0, 0

    def start(self, scenario: Scenario):
        self.messages = [{"role": "system", "content": persona(scenario)}]
        self.allowed = allowed_numbers(scenario) if scenario.detail.get("style") == "hard_v2" else None

    def _sample(self, messages):
        extra = {} if self.temperature is None else {"temperature": self.temperature}
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, max_tokens=300,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}}, **extra)
        if r.usage:
            self.tokens += r.usage.total_tokens
        return strip_think(r.choices[0].message.content)

    def _invented(self, text):
        return self.allowed is not None and any(n not in self.allowed for n in health_numbers(text))

    def reply(self, question: str) -> str:
        self.messages.append({"role": "user", "content": question})
        text = self._sample(self.messages)
        tries = 0
        while self._invented(text) and tries < self.max_retries:
            self.rejected += 1; tries += 1
            text = self._sample(self.messages + [{"role": "system", "content":
                "Reminder: you do not know any cholesterol or blood pressure number that is not written in your "
                "facts. Answer again, in character, and say you don't know those numbers instead of guessing."}])
        if self._invented(text):
            self.fallbacks += 1
            text = "Oh, I really don't know those numbers, sorry. Nobody ever told me."
        self.messages.append({"role": "assistant", "content": text})
        return text


class ScriptedPatient:
    """Keyword-based patient for tests without a model."""

    def start(self, scenario: Scenario):
        self.s, self.tokens = scenario, 0

    def reply(self, q: str) -> str:
        s, t, q = self.s, self.s.truth, q.lower()
        miss = s.detail.get("missing", []) if s.kind == "outside_labs" else []
        if "blood pressure" in q:
            return (f"At home it usually reads about {t.sbp:.0f} over 80." if "sbp" in miss
                    else "I don't check it at home.")
        if "cholesterol" in q and ("test" in q or "lab" in q or "check" in q):
            lip = [f"{n} {getattr(t, k):.0f}" for k, n in (("total_chol", "total cholesterol"), ("hdl", "HDL"),
                                                           ("ldl", "LDL")) if k in miss]
            return f"Yes, I have a printout. It says {', '.join(lip)}." if lip else "Not that I remember."
        if "smok" in q:
            return ("I started again a few months ago, about half a pack a day." if s.kind == "now_smoker"
                    else "Yes, about half a pack a day." if t.smoker else "No, I don't smoke.")
        if any(w in q for w in ("side effect", "muscle", "tried", "medicine", "statin", "pill")):
            if s.kind == "stopped_statin":
                return f"I stopped the {s.statin_name} months ago, I {s.detail['reason']}."
            if s.kind == "intolerance":
                return f"I tried {s.statin_name} but my muscles ached badly, so I stopped it."
            return "I take it every day, no problems." if t.on_statin else "I don't take any cholesterol medicine."
        return "I'm not sure."
