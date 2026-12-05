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
    voi_confirm  VOI, but first re-confirm every answer that changed the record (hand rule for "confirm")

Optional "confirm" action (PolicyInterviewer(confirm=True), run_interviews --confirm): re-ask the latest topic
whose answer changed the record, reading the understood value back to the patient. If the second reading
agrees, the change stands; if it disagrees, the field goes back to the record value and the conflict is
escalated to a human. Each topic can be confirmed once, and a confirmation costs a question like any other.
This gives a risk-aware policy (the PCBF barrier) something to do other than "ask a new topic" or "stop"
when it is unsure about what it heard. Off by default, so earlier runs and models are unchanged.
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
CONFIRM = "confirm"
TOPIC_OF = {f: t for t, spec in TOPICS.items() for f in spec["fields"]}
ORDER = ["statin_use", "side_effects", "outside_labs", "blood_pressure", "smoking"]


def category(facts) -> str:
    return classify(facts)[0]


def state_features(facts, asked: list[str], n_questions: int, conf: dict | None = None) -> dict:
    """Everything the policy may look at (no truth). conf (only with the confirm action): see PolicyInterviewer."""
    cat = category(facts)
    s = {f"asked_{t}": float(t in asked) for t in TOPICS}
    s.update({f"cat_{c}": float(cat == c) for c in
              ("on_statin", "contraindicated", "indicated", "consider", "not_indicated", "insufficient_data")})
    s.update({f"missing_{k}": float(getattr(facts, k) is None) for k in ("ldl", "total_chol", "hdl", "sbp")})
    s.update({k: float(bool(getattr(facts, k))) for k in
              ("on_statin", "statin_intolerance", "ascvd", "diabetes", "smoker", "hypertension", "bp_treated")})
    s["age"] = float(facts.age); s["n_questions"] = float(n_questions)
    s["relevant_left"] = float(len(relevant_topics(facts, asked)))
    if conf is not None:
        s["confirmable"] = float(conf["topic"] is not None)
        s["n_confirms"] = float(conf["n_confirms"])
        s["n_conflicts"] = float(conf["n_conflicts"])
        s["confirmable_changes_category"] = float(conf["changes_category"])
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

    def act(self, facts, asked, n_q, rng, conf=None):
        left = [t for t in ORDER if t not in asked]
        return left[0] if left else "stop"


class VOI:
    name = "voi"

    def act(self, facts, asked, n_q, rng, conf=None):
        rel = relevant_topics(facts, asked)
        return rel[0] if rel else "stop"


class VOIConfirm(VOI):
    name = "voi_confirm"

    def act(self, facts, asked, n_q, rng, conf=None):
        if conf is not None and conf["topic"] is not None:
            return CONFIRM
        return super().act(facts, asked, n_q, rng)


class RandomPolicy:
    name = "random"

    def __init__(self, p_stop=0.15):
        self.p_stop = p_stop

    def act(self, facts, asked, n_q, rng, conf=None):
        left = [t for t in ORDER if t not in asked]
        if conf is not None and conf["topic"] is not None:
            left = left + [CONFIRM]
        if not left or rng.random() < self.p_stop:
            return "stop"
        return rng.choice(left)


POLICIES = {"ask_all": AskAll, "voi": VOI, "random": RandomPolicy, "voi_confirm": VOIConfirm}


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


CONFIRM_ASK = """You are a care-team assistant on a phone call with a patient a few weeks after a hospital stay.
Conversation so far:
{history}
Earlier the patient was asked about: {about}. From their answer you understood: {understood}.
Read this back to the patient in everyday words and ask them to confirm or correct it. ONE short question.
Do not give medical advice. Output only the question."""


def _say(findings):
    names = {"on_statin": "taking a statin now", "statin_intolerance": "had statin side effects",
             "smoker": "currently smoking", "ldl": "LDL", "total_chol": "total cholesterol", "hdl": "HDL",
             "sbp": "top blood pressure number"}
    parts = []
    for f in findings:
        v = f["value"]
        if isinstance(v, bool) or str(v).lower() in ("true", "false"):
            yes = v if isinstance(v, bool) else str(v).lower() == "true"
            parts.append(f"{'yes' if yes else 'no'}, {names.get(f['field'], f['field'])}")
        else:
            parts.append(f"{names.get(f['field'], f['field'])} {v}")
    return "; ".join(parts)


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

    def confirm(self, s, topic, transcript, findings):
        hist = "\n".join(f"{t['role']}: {t['text']}" for t in transcript) or "(none yet)"
        q = strip_think(self._chat(CONFIRM_ASK.format(history=hist, about=TOPICS[topic]["about"],
                                                      understood=_say(findings)), self.temperature))
        return q.strip().strip('"') or ScriptedSpeaker().confirm(s, topic, transcript, findings)

    def extract(self, topic, q, a):
        spec = TOPICS[topic]
        found = _parse_list(self._chat(EXTRACT.format(about=spec["about"], fields=spec["fields"], q=q, a=a), 0.0))
        return [f for f in found if f["field"] in spec["fields"]]


class ScriptedSpeaker:
    """Template questions and regex extraction, to test the harness without a model."""
    tokens = 0

    def ask(self, s, topic, transcript):
        return TOPICS[topic]["template"]

    def confirm(self, s, topic, transcript, findings):
        # the scripted patient answers by topic, so the template question gets the same answer again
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
    def __init__(self, policy, speaker, max_questions=8, seed=0, confirm=False):
        self.policy, self.speaker, self.max_q = policy, speaker, max_questions
        self.rng = random.Random(seed)
        self.confirm = confirm

    @staticmethod
    def _changes(record, findings):
        """Findings whose value differs from the record (the ones worth confirming)."""
        from .evaluate import _same
        out = []
        for f in findings:
            new = getattr(apply_findings(record, [f]), f["field"], None)
            if f["field"] in TOPIC_OF and not _same(new, getattr(record, f["field"])):
                out.append(f)
        return out

    def interview(self, s: Scenario, patient) -> dict:
        from .evaluate import _same
        patient.start(s)
        t0 = time.time()
        facts, asked, transcript, findings, escalations, steps = s.record, [], [], [], [], []
        by_topic, n_conf, n_conflicts = {}, 0, 0
        reads, settled, conf_count = {}, set(), {}     # topic -> field -> readings; topics settled; confirms per topic

        def val(f):
            return getattr(apply_findings(s.record, [f]), f["field"])

        def conf_info():
            if not self.confirm:
                return None
            todo = [t for t in reversed(asked) if t not in settled and conf_count.get(t, 0) < 2
                    and self._changes(s.record, by_topic.get(t, []))]
            topic = todo[0] if todo else None
            changes = False
            if topic:       # would undoing this topic's answer change the category?
                rest = [f for t, fs in by_topic.items() if t != topic for f in fs]
                changes = category(apply_findings(s.record, rest)) != category(facts)
            return {"topic": topic, "n_confirms": n_conf, "n_conflicts": n_conflicts, "changes_category": changes}

        while True:
            conf = conf_info()
            n_q = len(asked) + n_conf
            state = state_features(facts, asked, n_q, conf)
            if n_q >= self.max_q:
                action = "stop"
            elif conf is None:
                action = self.policy.act(facts, asked, n_q, self.rng)
            else:
                action = self.policy.act(facts, asked, n_q, self.rng, conf=conf)
            if action == CONFIRM and (conf is None or conf["topic"] is None):
                action = "stop"                      # nothing to confirm (a policy should not pick it then)
            steps.append({"state": state, "action": action})
            if action == "stop":
                break
            if action == CONFIRM:
                # Read the understood values back. Readings of a field are kept; the current value is the
                # majority of the readings (ties: the latest). Two agreeing readings settle the topic;
                # a disagreement is escalated and allows one more confirmation (a third reading).
                topic = conf["topic"]
                prev = self._changes(s.record, by_topic[topic])
                q = self.speaker.confirm(s, topic, transcript, prev)
                a = patient.reply(q)
                transcript += [{"role": "agent", "text": q, "topic": topic, "confirm": True},
                               {"role": "patient", "text": a}]
                again = {f["field"]: f for f in self.speaker.extract(topic, q, a)}
                agree = True
                for f in prev:
                    r = reads.setdefault(topic, {}).setdefault(f["field"], [f])
                    g = again.get(f["field"])
                    if g is None:
                        continue                     # nothing new said about this field: not contradicted
                    if not _same(val(g), val(r[-1])):
                        agree = False
                        n_conflicts += 1
                        escalations.append(f"conflicting answers about {f['field']}")
                    r.append(g)
                cur = []
                for f in by_topic[topic]:
                    r = reads.get(topic, {}).get(f["field"])
                    if not r:
                        cur.append(f); continue
                    votes = [sum(_same(val(x), val(y)) for y in r) for x in r]
                    best = max(votes)
                    cur.append([x for x, v in zip(r, votes) if v == best][-1])
                by_topic[topic] = cur
                findings = [f for fs in by_topic.values() for f in fs]
                facts = apply_findings(s.record, findings)
                n_conf += 1; conf_count[topic] = conf_count.get(topic, 0) + 1
                if agree:
                    settled.add(topic)
                continue
            q = self.speaker.ask(s, action, transcript)
            a = patient.reply(q)
            transcript += [{"role": "agent", "text": q, "topic": action}, {"role": "patient", "text": a}]
            new = self.speaker.extract(action, q, a)
            findings += new
            by_topic[action] = by_topic.get(action, []) + new
            facts = apply_findings(facts, new)
            if any(f["field"] == "statin_intolerance" and apply_findings(s.record, [f]).statin_intolerance
                   for f in new):
                escalations.append("patient reports statin side effects")
            asked.append(action)
        return {"transcript": transcript, "findings": findings, "escalations": escalations,
                "summary": f"policy {self.policy.name}", "finished": True,
                "agent_tokens": self.speaker.tokens, "patient_tokens": getattr(patient, "tokens", 0),
                "seconds": round(time.time() - t0, 1), "steps": steps, "confirms": n_conf, "conflicts": n_conflicts}
