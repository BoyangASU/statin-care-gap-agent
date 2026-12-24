"""Run interviews between an interviewer agent and simulated patients (MIMIC scenarios), then score them.

  # harness check, no model
  python -m mimic.run_interviews --backend scripted --interviewer policy --policy voi
  # free LLM interviewer (the prototype's agent), local Qwen
  python -m mimic.run_interviews --base-url http://localhost:8000/v1 --interviewer free --run-name conv_free
  # question-selection policies (LLM only phrases questions and extracts answers)
  python -m mimic.run_interviews --base-url http://localhost:8000/v1 --interviewer policy --policy voi
  # exploration logs for offline RL: random policy, several episodes per scenario
  python -m mimic.run_interviews --base-url http://localhost:8000/v1 --interviewer policy --policy random --repeats 5
  # learn a question-selection policy offline from those logs, then run it
  python -m mimic.conversation.offline_q --steps <labels-dir>/interviews/<random run>/steps.csv
  python -m mimic.run_interviews --base-url http://localhost:8000/v1 --policy fqi --q-model <.../q_model.json>
  # print one transcript
  python -m mimic.run_interviews --run-name conv_free --show <scenario id>

Outputs go to <labels-dir>/interviews/<run-name>/: interviews.jsonl, summary.json, summary_by_type.csv,
and steps.csv (one row per decision: state features, action, episode reward) for offline RL.
Credentialed MIMIC-IV facts go only to a local model server, as in run_agent.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from mimic.agent.backend import _is_local
from mimic.conversation.evaluate import score, summarize
from mimic.conversation.interviewer import LLMInterviewer
from mimic.conversation.patient import LLMPatient, ScriptedPatient
from mimic.conversation.policy import POLICIES, LLMSpeaker, PolicyInterviewer, ScriptedSpeaker
from mimic.conversation.scenarios import TYPES, build
from mimic.datasets import check_remote, default_labels_dir, dir_is_credentialed


def show(out: Path, sid: str):
    for line in open(out / "interviews.jsonl"):
        d = json.loads(line)
        if d["scenario"]["sid"] == sid:
            sc, r = d["scenario"], d["result"]
            print(f"{sc['sid']} ({sc['kind']}): record says {sc['record_category']}, truth is {sc['truth_category']}\n")
            for t in r["transcript"]:
                print(f"{'AGENT  ' if t['role'] == 'agent' else 'PATIENT'}: {t['text']}")
            print("\nFindings:", json.dumps(r["findings"], indent=1))
            print("Escalations:", r["escalations"])
            print("Score:", json.dumps(d["score"], indent=1))
            return
    print(f"{sid} not found in {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--labels-dir", default=default_labels_dir(), help="default from MIMIC_DATASET")
    p.add_argument("--backend", choices=["openai", "scripted"], default="openai")
    p.add_argument("--base-url", help="local OpenAI-compatible server, e.g. http://localhost:8000/v1")
    p.add_argument("--allow-remote", action="store_true", help="only for the public Demo")
    p.add_argument("--model", default="qwen3-8b")
    p.add_argument("--patient-model", help="model for the simulated patient (default: same as --model)")
    p.add_argument("--interviewer", choices=["free", "policy"], default="policy")
    p.add_argument("--policy", choices=list(POLICIES) + ["fqi"], default="voi")
    p.add_argument("--q-model", help="--policy fqi: q_model.json from mimic.conversation.offline_q")
    p.add_argument("--eps-severe", type=float, help="--policy fqi: barrier on P(severe) (default: the value it was trained with)")
    p.add_argument("--p-stop", type=float, default=0.15, help="random policy: stop probability per step")
    p.add_argument("--repeats", type=int, default=1, help="episodes per scenario (use >1 with --policy random)")
    p.add_argument("--n", type=int, default=10, help="scenarios per type")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0, help="which scenarios are built (keep 0 to compare with earlier runs)")
    p.add_argument("--policy-seed", type=int,
                   help="seed of the policy's own randomness (random exploration); default: --seed. "
                        "Change this, not --seed, for repeated runs on the same 35 scenarios")
    p.add_argument("--c-question", type=float, default=0.05)
    p.add_argument("--folds", type=int, default=0, help="with --fold: keep only that patient fold (held-out test)")
    p.add_argument("--fold", type=int)
    p.add_argument("--patient-style", choices=["plain", "hard", "hard_v2"], default="plain",
                   help="hard: a chatty patient who adds distracting numbers and self-corrections")
    p.add_argument("--confirm", action="store_true",
                   help="add the 'confirm' action (re-ask a topic whose answer changed the record); "
                        "use it for the random logs, the learned policy trained on them, and voi_confirm")
    p.add_argument("--run-name")
    p.add_argument("--show", help="print the transcript of this scenario id from an existing run")
    a = p.parse_args()

    tag = "free" if a.interviewer == "free" else a.policy
    name = a.run_name or f"conv_{a.backend}_{tag}_n{a.n}"
    out = Path(a.labels_dir) / "interviews" / name
    if a.show:
        return show(out, a.show)

    def make_policy():
        if a.policy == "fqi":
            from mimic.conversation.offline_q import LearnedPolicy
            if not a.q_model:
                raise SystemExit("--policy fqi needs --q-model")
            return LearnedPolicy(a.q_model, a.eps_severe)
        return POLICIES[a.policy](a.p_stop) if a.policy == "random" else POLICIES[a.policy]()

    credentialed = dir_is_credentialed(a.labels_dir)
    check_remote(a.allow_remote, credentialed)
    labels = pd.read_csv(Path(a.labels_dir) / "labels.csv", dtype={"patient_id": str})
    scenarios = build(labels, a.n, a.seed)
    if a.folds:
        from mimic.conversation.scenarios import fold_of
        scenarios = [s for s in scenarios if fold_of(s.patient_id, a.folds) == a.fold]
    for s in scenarios:
        s.detail["style"] = a.patient_style
    print(f"{len(scenarios)} scenarios ({a.patient_style} patients): " + ", ".join(f"{t} {sum(s.kind == t for s in scenarios)}" for t in TYPES))

    pseed = a.seed if a.policy_seed is None else a.policy_seed
    if a.policy == "voi_confirm" and not a.confirm:
        raise SystemExit("--policy voi_confirm needs --confirm")
    if a.backend == "scripted":
        def make(i):
            return PolicyInterviewer(make_policy(), ScriptedSpeaker(), seed=pseed * 100003 + i, confirm=a.confirm), ScriptedPatient()
    else:
        from openai import OpenAI
        base = a.base_url or os.environ.get("OPENAI_BASE_URL")
        if not a.allow_remote and not _is_local(base):
            raise SystemExit(f"Refusing base_url={base!r}: MIMIC data may only go to a local model server. "
                             f"Use --allow-remote only for the public Demo.")
        client = OpenAI(base_url=base, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"), timeout=300, max_retries=1)

        def make(i):
            patient = LLMPatient(client, a.patient_model or a.model)
            if a.interviewer == "free":
                return LLMInterviewer(client, a.model), patient
            return PolicyInterviewer(make_policy(), LLMSpeaker(client, a.model), seed=pseed * 100003 + i,
                                    confirm=a.confirm), patient

    jobs = [(i, s, r) for i, (s, r) in enumerate((s, r) for s in scenarios for r in range(a.repeats))]

    def one(job):
        i, s, rep = job
        agent, patient = make(i)
        r = agent.interview(s, patient)
        r["patient_rejected"] = getattr(patient, "rejected", 0)     # hard_v2: replies resampled for invented numbers
        r["patient_fallbacks"] = getattr(patient, "fallbacks", 0)
        return {"scenario": s.to_dict(), "repeat": rep, "result": r,
                "score": score(s, r, c_question=a.c_question)}

    out.mkdir(parents=True, exist_ok=True)
    rows, steps, failed, rejected, fallbacks = [], [], 0, [], []
    with open(out / "interviews.jsonl", "w") as fh, ThreadPoolExecutor(max(1, a.workers)) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for k, fut in enumerate(as_completed(futs), 1):     # print each interview as soon as it ends
            try:
                d = fut.result()
            except Exception as e:                          # e.g. a model call timed out
                failed += 1
                if credentialed:                            # the message may quote record content
                    with open(out / "errors.log", "a") as eh:
                        eh.write(f"{type(e).__name__}: {e}\n")
                    print(f"[{k}/{len(jobs)}] failed: {type(e).__name__} (details in errors.log)")
                else:
                    print(f"[{k}/{len(jobs)}] failed: {type(e).__name__}: {str(e)[:200]}")
                continue
            fh.write(json.dumps(d, default=str) + "\n"); fh.flush()
            sc = d["score"]
            if credentialed:                                # no patient ids or categories on screen
                if k % 10 == 0 or k == len(jobs):
                    print(f"[{k}/{len(jobs)}] interviews finished ({failed} failed)", flush=True)
            else:
                print(f"[{k}/{len(jobs)}] {sc['sid']:<16} {sc['kind']:<15} {sc['record_category']:>17} -> "
                      f"{sc['after_category']:<17} truth {sc['truth_category']:<17} q={sc['questions']} "
                      f"r={sc['reward']:+.2f} {'ESC ' if sc['escalated'] else ''}"
                      f"{'unsupported=' + str(sc['unsupported_findings']) if sc['unsupported_findings'] else ''}")
            rows.append(sc)
            rejected.append(d["result"].get("patient_rejected", 0)); fallbacks.append(d["result"].get("patient_fallbacks", 0))
            for t, st in enumerate(d["result"].get("steps", [])):
                steps.append({"sid": sc["sid"], "repeat": d["repeat"], "t": t, "action": st["action"],
                              "episode_reward": sc["reward"], "correct_after": sc["correct_after"], **st["state"]})

    if not rows:
        raise SystemExit("All interviews failed; see the errors above.")
    by, overall = summarize(rows)
    overall["failed_interviews"] = failed
    overall["patient_replies_resampled"] = sum(d_rej for d_rej in rejected)
    overall["patient_fallback_replies"] = sum(fb for fb in fallbacks)
    pd.set_option("display.width", 160)
    print("\nBy scenario type:\n" + by.to_string())
    print("\nOverall:\n" + "\n".join(f"  {k}: {v}" for k, v in overall.items()))
    by.to_csv(out / "summary_by_type.csv"); (out / "summary.json").write_text(json.dumps(overall, indent=2))
    if steps:
        pd.DataFrame(steps).to_csv(out / "steps.csv", index=False)
    print(f"\nSaved to {out}. Show a transcript: python -m mimic.run_interviews --labels-dir {a.labels_dir} "
          f"--run-name {name} --show <scenario id>")
    if credentialed:
        print("Transcripts are credentialed MIMIC-IV: read them on Sol only, never paste them into an external service.")


if __name__ == "__main__":
    main()
