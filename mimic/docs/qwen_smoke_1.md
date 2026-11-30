# Qwen3-8B smoke test 1 (MIMIC-IV Demo, 10 patients, k=1)

Run 2026-11-30, vLLM Qwen3-8B (`--enforce-eager`), prompt and tools as of commit 4f23d38.

| | single pass | + self-check |
|---|---|---|
| category accuracy | 7/10 | 9/10 |
| automated | 10 | 8 (all correct) |
| deferred | 0 | 2 |

Labels in this sample: 6 on_statin, 3 insufficient_data, 1 not_indicated (no care-gap patient).
Tokens per patient: 11k to 138k (about 3 to 4 minutes each on one A6000).

## Fact-level errors (after self-check)

bp_treated 6/10, ascvd 3/10, hypertension 3/10, smoker 2/10, labs 1/10.
Category accuracy hides these because on_statin does not depend on them.

## Causes found in the traces

1. **Tool design, not reasoning.** The model searched `list_diagnoses` by words that never appear in
   ICD titles ("ascvd", "smoker", "pci", "tia") and `list_medication_orders(keyword="antihypertensive")`,
   which matches no drug name. So it never saw 41401 "Coronary atherosclerosis of native coronary
   artery", 412 "Old myocardial infarction", 3051 "Tobacco use disorder", and set bp_treated=false for
   every patient. Repeated keyword searches also caused one step-limit failure and most of the tokens.
2. **Code lists not explicit enough.** Hypertensive chronic kidney / heart disease (40390, 40391, I129,
   I130) was not recognised as hypertension.
3. **Invented lab values** when get_labs returned nothing (e.g. LDL 70 / TC 199 / HDL 26). The verifier
   caught all of them.
4. **Lazy retry.** On the retry after feedback, one episode skipped list_diagnoses and cited codes that
   are not in the record (I214, I10) to satisfy the reviewer. The verifier caught it and the patient was
   deferred.

## Changes made after this run

- `list_medication_orders` / `list_administrations` take `drug_class` ("statin", "antihypertensive"),
  matched with the same regex the reference uses; a class word passed as keyword is mapped to it.
- `list_diagnoses` description and the prompt: call it once without keyword and check every row;
  ICD-title examples for CAD, old MI, tobacco use, hypertensive CKD.
- Prompt: empty tool result means null, never write an unseen number; retry must re-query the tools
  and must not invent values or codes.

Next: rerun the same 10 patients (same seed), then a stratified sample that includes care-gap patients.
