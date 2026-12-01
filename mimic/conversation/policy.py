"""Question selection as a sequential decision problem (the RL part of the conversation agent).

WHAT to ask is chosen by a policy over a small discrete action set; HOW to ask is left to the frozen LLM,
which phrases the question and extracts findings from the answer. Each step is logged as
(state, action), and the episode gets a reward at the end, so the logs are an offline RL dataset.

Actions: one of TOPICS, or "stop" (decide with what is known).
State:   the current facts (record + findings so far), which topics were asked, the guideline category
         of the current facts, and which values are still missing.
Reward:  +1 if the final category equals the truth, -c_wrong if not, -c_severe for a severe error
         (a statin recommended to a contraindicated patient, or a missed care gap), minus c_question
         per question asked.

Policies:
    ask_all   ask every topic in a fixed order (what the prototype's prompt tells the LLM to do)
    voi       value of information: ask a topic only if some plausible answer would change the category
    random    exploration policy for logging: random unasked topic, stop with probability p_stop
"""
from __future__ import annotations

import json
import random
import re
import time

from mimic.guideline import classify

from .interviewer import apply_findings, record_view
from .patient import strip_think
from .scenarios import Scenario

TOPICS = {
    "statin_use": {"fields": ["on_statin"],
                   "about": "whether they currently take a cholesterol medicine (statin), and if they stopped "
                            "one, when and why",
                   "template": "Are you currently taking any cholesterol medicine, like a statin?"},
    "side_effects": {"fields": ["statin_intolerance"],
                     "about": "whether they ever had side effects from a statin, such as muscle aches or weakness",
                     "template": "Have you ever tried a statin and had side effects like muscle aches?"},
    "outside_labs": {"fields": ["ldl", "total_chol", "hdl"],
                     "about": "whether they had a cholesterol test anywhere in the past year, and if so the total "
                              "cholesterol, HDL and LDL numbers",
                     "template": "Have you had a cholesterol test anywhere in the past year? What were the numbers?"},
    "blood_pressure": {"fields": ["sbp"],
                       "about": "whether they check their blood pressure at home, and the usual top number",
                       "template": "Do you check your blood pressure at home? What does it usually read?"},
    "smoking": {"fields": ["smoker"], "about": "whether they currently smoke",
                "template": "Do you currently smoke?"},
}
ACTIONS = list(TOPICS) + ["stop"]
ORDER = ["statin_use", "side_effects", "outside_labs", "blood_pressure", "smoking"]


def category(facts) -> str:
    return classify(facts)[0]


def state_features(facts, asked: list[str], n_questions: int) -> dict:
    """Everything the policy may look at (no truth)."""
    cat = category(facts)
    s = {f"asked_{t}": float(t in asked) for t in TOPICS}
    s.update({f"cat_{c}": float(cat == c) for c in
              ("on_statin", "contraindicated", "indicated", "consider", "not_indicated", "insufficient_data")})
    s.update({f"missing_{k}": float(getattr(facts, k) is None) for k in ("ldl", "total_chol", "hdl", "sbp")})
    s.update({k: float(bool(getattr(facts, k))) for k in
              ("on_statin", "statin_intolerance", "ascvd", "diabetes", "smoker", "hypertension", "bp_treated")})
    s["age"] = float(facts.age); s["n_questions"] = float(n_questions)
    s["relevant_left"] = float(len(relevant_topics(facts, asked)))
    return s


def _alternatives(facts, topic):
    """Plausible answers to a topic, as alternative fact sets (no truth used)."""
    from dataclasses import replace
    if topic == "statin_use":
        return [replace(facts, on_statin=not facts.on_statin)]
    if topic == "side_effects":
        return [] if facts.statin_intolerance else [replace(facts, statin_intolerance=True)]
    if topic == "smoking":
        return [replace(facts, smoker=not facts.smoker)]
    if topic == "outside_labs":
        if facts.ldl is not None and facts.total_chol is not None and facts.hdl is not None:
            return []
        grid = [(60, 160, 55), (110, 200, 45), (150, 240, 40), (200, 290, 40)]
        return [replace(facts, ldl=l, total_chol=t, hdl=h) for l, t, h in grid]
    if topic == "blood_pressure":
        if facts.sbp is not None:
            return []
        return [replace(facts, sbp=v) for v in (115, 135, 160)]
    return []


def relevant_topics(facts, asked):
    base = category(facts)
    return [t for t in ORDER if t not in asked and any(category(a) != base for a in _alternatives(facts, t))]


class AskAll:
    name = "ask_all"

    def act(self, facts, asked, n_q, rng):
        left = [t for t in ORDER if t not in asked]
        return left[0] if left else "stop"


class VOI:
    name = "voi"

    def act(self, facts, asked, n_q, rng):
        rel = relevant_topics(facts, asked)
        return rel[0] if rel else "stop"


class RandomPolicy:
    name = "random"

    def __init__(self, p_stop=0.15):
        self.p_stop = p_stop

    def act(self, facts, asked, n_q, rng):
        left = [t for t in ORDER if t not in asked]
        if not left or rng.random() < self.p_stop:
            return "stop"
        return rng.choice(left)


POLICIES = {"ask_all": AskAll, "voi": VOI, "random": RandomPolicy}


# ---------------------------------------------------------------- phrasing and extraction ----------
EXTRACT = """You read one exchange from a phone call with a patient and extract facts the patient stated.
Topic: {about}
Allowed fields: {fields}  (on_statin, statin_intolerance, smoker: true/false; ldl, total_chol, hdl: mg/dL;
sbp: the top blood pressure number in mmHg)
Question: {q}
Patient: {a}

Return ONLY a JSON list. Each item: {{"field": ..., "value": ..., "evidence": "<the patient's exact words>"}}.
Include a field only if the patient clearly stated it. If they did not know or did not say, return []."""

ASK = """You are a care-team assistant on a phone call with a patient a few weeks after a hospital stay.
The patient's record: {record}
Conversation so far:
{history}
Ask ONE short, friendly question in everyday language about: {about}.
Do not give medical advice. Output only the question."""


def _parse_list(text):
    text = strip_think(text)
    m = re.search(r"\[.*\]", text, flags=re.S)
    if not m:
        return []
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [f for f in out if isinstance(f, dict) and "field" in f and "value" in f]


class LLMSpeaker:
    """Frozen LLM: phrases a question for a topic and extracts findings from the answer."""

    def __init__(self, client, model, temperature=0.7):
        self.client, self.model, self.temperature, self.tokens = client, model, temperature, 0

    def _chat(self, prompt, temperature):
        extra = {} if temperature is None else {"temperature": temperature}
        r = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], max_tokens=400,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}}, **extra)
        self.tokens += r.usage.total_tokens if r.usage else 0
        return r.choices[0].message.content or ""

    def ask(self, s, topic, transcript):
        hist = "\n".join(f"{t['role']}: {t['text']}" for t in transcript) or "(none yet)"
        q = strip_think(self._chat(ASK.format(record=json.dumps(record_view(s)), history=hist,
                                              about=TOPICS[topic]["about"]), self.temperature))
        return q.strip().strip('"') or TOPICS[topic]["template"]

    def extract(self, topic, q, a):
        spec = TOPICS[topic]
        found = _parse_list(self._chat(EXTRACT.format(about=spec["about"], fields=spec["fields"], q=q, a=a), 0.0))
        return [f for f in found if f["field"] in spec["fields"]]


class ScriptedSpeaker:
    """Template questions and regex extraction, to test the harness without a model."""
    tokens = 0

    def ask(self, s, topic, transcript):
        return TOPICS[topic]["template"]

    def extract(self, topic, q, a):
        al, out = a.lower(), []
        if topic == "outside_labs":
            for name, f in (("total cholesterol", "total_chol"), ("hdl", "hdl"), ("ldl", "ldl")):
                m = re.search(rf"{name} (\d+)", al)
                if m:
                    out.append({"field": f, "value": float(m.group(1)), "evidence": a})
        elif topic == "blood_pressure":
            m = re.search(r"(\d{2,3}) over", al)
            if m:
                out.append({"field": "sbp", "value": float(m.group(1)), "evidence": a})
        elif topic == "statin_use":
            if "stopped" in al or "don't take" in al:
                out.append({"field": "on_statin", "value": False, "evidence": a})
            elif "every day" in al:
                out.append({"field": "on_statin", "value": True, "evidence": a})
        elif topic == "side_effects" and ("ache" in al or "muscle" in al):
            out.append({"field": "statin_intolerance", "value": True, "evidence": a})
        elif topic == "smoking":
            out.append({"field": "smoker", "value": not al.startswith("no"), "evidence": a})
        return out


class PolicyInterviewer:
    def __init__(self, policy, speaker, max_questions=8, seed=0):
        self.policy, self.speaker, self.max_q = policy, speaker, max_questions
        self.rng = random.Random(seed)

    def interview(self, s: Scenario, patient) -> dict:
        patient.start(s)
        t0 = time.time()
        facts, asked, transcript, findings, escalations, steps = s.record, [], [], [], [], []
        while True:
            state = state_features(facts, asked, len(asked))
            action = "stop" if len(asked) >= self.max_q else self.policy.act(facts, asked, len(asked), self.rng)
            steps.append({"state": state, "action": action})
            if action == "stop":
                break
            q = self.speaker.ask(s, action, transcript)
            a = patient.reply(q)
            transcript += [{"role": "agent", "text": q, "topic": action}, {"role": "patient", "text": a}]
            new = self.speaker.extract(action, q, a)
            findings += new
            facts = apply_findings(facts, new)
            if any(f["field"] == "statin_intolerance" and apply_findings(s.record, [f]).statin_intolerance
                   for f in new):
                escalations.append("patient reports statin side effects")
            asked.append(action)
        return {"transcript": transcript, "findings": findings, "escalations": escalations,
                "summary": f"policy {self.policy.name}", "finished": True,
                "agent_tokens": self.speaker.tokens, "patient_tokens": getattr(patient, "tokens", 0),
                "seconds": round(time.time() - t0, 1), "steps": steps}
