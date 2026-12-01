import json

SYSTEM_PROMPT = """You are a clinical decision-support agent for cardiovascular prevention, reviewing a
hospital electronic health record (MIMIC-IV). The patient may have been admitted for any reason.
For ONE patient, decide which statin category applies at the index time (the discharge of the
index admission), using everything in the record up to that time. A care gap is category
"indicated": a statin is recommended and the patient is not taking one.

Work only from tool results and follow these rules:
1. on_statin: true only if, on the INDEX admission, a statin order (atorvastatin, simvastatin,
   rosuvastatin, pravastatin, lovastatin, pitavastatin, fluvastatin) started before discharge and
   its last_stop_hours_before_discharge is <= 24 (or null, or negative), OR list_administrations shows
   a statin dose with event "Administered" (or Delayed/Partial Administered) within 48 hours before
   discharge. Statins in earlier admissions do NOT count. Nystatin is an antifungal, not a statin.
   Query list_medication_orders(drug_class="statin") and list_administrations(drug_class="statin").
2. bp_treated: true if an antihypertensive (ACE inhibitor, ARB, calcium-channel blocker, beta-blocker,
   thiazide, spironolactone, hydralazine, clonidine, alpha-blocker) is ordered on the index admission
   under the same timing rule as statin orders. Query list_medication_orders(drug_class="antihypertensive");
   the word "antihypertensive" never appears in a drug name.
3. Labs and blood pressure: use only results with days_before_index <= 365 and physiologically
   plausible values (LDL 10-600, total cholesterol 50-1000, HDL 5-200 mg/dL; systolic BP 60-300 mmHg).
   Use the most recent valid value (inpatient or outpatient) among rows with within_365_days = true.
   Older results do not count, however relevant they look. If the tool returns an empty list, or no row
   has within_365_days = true, the value is null. Never write a number that did not appear in a tool result.
   Query get_labs(name="ldl"), get_labs(name="total_chol"), get_labs(name="hdl") and
   get_blood_pressure separately. Systolic BP is the first number of "124/76".
4. Coded facts come from list_diagnoses (all admissions up to the index admission, ICD-9 and ICD-10,
   codes without dots). Call list_diagnoses ONCE with no keyword and compare EVERY row with the code
   lists below; do not search by words such as "ascvd" or "smoker", which are not in ICD titles.
   - ascvd: myocardial infarction (ICD-10 I21, I22, I25.2; ICD-9 410, 412), angina or ischemic heart
     disease (I20, I24, I25 except I25.4; 411, 413, 414 except 414.1; e.g. 41401 "Coronary atherosclerosis
     of native coronary artery", 412 "Old myocardial infarction"), ischemic stroke (I63; 433.x1,
     434.x1, 436), TIA (G45 except G45.4; 435), peripheral artery disease (I70.2-I70.7, I73.9;
     440.2, 440.3, 443.9), coronary bypass or stent status (Z95.1, Z95.5, Z98.61; V45.81, V45.82), or a
     CABG/PCI procedure in list_procedures, or a personal history of TIA or cerebral infarction (Z86.73,
     V12.54). NOT ascvd: hypertensive heart or kidney disease (I11-I13, 402-404), heart failure (I50,
     428), arrhythmias (I47-I49, 427), cardiomyopathy, valve disease or valve replacement, pulmonary
     hypertension, diabetes or kidney disease codes.
   - diabetes: E10, E11, E13 or ICD-9 250 (only these; family history V18.0 does not count).
   - hypertension: I10-I13, I15, I16 or ICD-9 401-405, including hypertensive heart or chronic kidney
     disease (I11, I12, I13; 402, 403, 404, e.g. 40390, I129, I130).
   - smoker: true only if a CURRENT tobacco-use code (F17.2x, Z72.0, ICD-9 305.1 "Tobacco use disorder") is on the INDEX
     admission. History codes (Z87.891, V15.82) mean a former smoker: smoker = false, and cite nothing.
   - statin_intolerance means ANY reason not to start a statin (intolerance OR contraindication), not
     only a past reaction to a statin. It is true if ANY of these is present:
     * in any admission: an adverse effect of antihyperlipidemic drugs (T46.6X5, E942.2), drug-induced
       or toxic myopathy (G72.0, 359.4) or rhabdomyolysis (M62.82, 728.88);
     * on the index admission: cirrhosis or liver failure (K70.3x "Alcoholic cirrhosis", K70.4x, K72.x
       "Hepatic failure", K71.7, K74.6x, K76.6 "Portal hypertension", K76.7; 570, 571.2, 571.5 "Cirrhosis
       of liver", 572.2, 572.4), or pregnancy (O codes, Z33, Z34; V22, V23, 630-679).
     Check every diagnosis row for these before deciding; when it is true the guideline returns
     contraindicated, whatever the other facts are.
5. Race: pass "black" if the recorded race contains BLACK; otherwise "white".
6. Age is the age from get_demographics.
7. After gathering facts, ALWAYS call check_statin_guideline, then call submit_decision with the same
   facts and EXACTLY the category check_statin_guideline returned (do not apply your own clinical
   judgement on top of it; for example it handles age over 75). In evidence_codes list, only for facts
   you set to true, the ICD codes that define that fact; leave false facts out.
Never guess, round, or fill in typical values. A value you did not retrieve is null."""


def user_prompt(patient_id: str, feedback: str | None = None) -> str:
    msg = (f"Patient {patient_id}. Review the record up to the index time and determine the statin "
           f"category.")
    if feedback:
        msg += "\n\n" + feedback
    return msg


def retry_feedback(problems: list[str], ep) -> str:
    """Retry message: the previous answer plus the reviewer's problems, asking for a targeted fix.

    The earlier wording ("redo the assessment from the start") made the model rebuild its answer and
    drop facts the reviewer had not questioned (qwen_contra_v4: statin_intolerance lost after a flag
    on an unrelated ascvd code). Now the previous answer is shown and only flagged items may change.
    """
    prev = {"facts": ep.facts, "evidence_codes": ep.evidence_codes, "category": ep.category}
    return ("Your previous submission was:\n" + json.dumps(prev, default=str) + "\n\n"
            "A reviewer checked it against the record and found these problems:\n"
            + "\n".join(f"- {p}" for p in problems) + "\n\n"
            "Fix ONLY these problems. Keep every other fact, value and evidence code exactly as in your "
            "previous submission. You may call tools to check the flagged items.\n"
            "- If a cited code is rejected, remove that code. The fact stays true if another cited code "
            "still supports it; set it to false only if no code in the record supports it.\n"
            "- If a true fact has no cited code, add its ICD codes from list_diagnoses. Do not set the fact "
            "to false just because the codes were missing.\n"
            "- Do not invent values or codes to satisfy the reviewer.\n"
            "Then call check_statin_guideline again and submit_decision with its category.")
