"""Conversation agent for MIMIC-IV (step 2): fill or correct what the record misses by asking the patient.

Ported from the prototype's src/statin_agent/conversation/, with two changes:
  * scenarios are built from MIMIC patient-level reference facts (labels.csv), and the
    "outside_labs" scenario starts from real insufficient_data patients;
  * besides the free LLM interviewer, a PolicyInterviewer separates WHAT to ask (a discrete
    question-selection policy, the RL part) from HOW to ask (the frozen LLM phrases the question
    and extracts findings). Every step is logged for offline RL.

Simulated patients and the interviewer run on the local Qwen server only.
"""
