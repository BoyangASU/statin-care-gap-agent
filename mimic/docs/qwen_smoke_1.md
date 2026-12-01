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

# Smoke test 2 (same 10 patients, Sol A100/H100 80 GB, after the tool fixes)

| | test 1 | test 2 |
|---|---|---|
| category accuracy, single pass | 7/10 | 6/10 |
| automated after self-check (all correct both times) | 8 | 4 |
| bp_treated / hypertension / smoker errors after self-check | 6 / 3 / 2 | 1 / 0 / 0 |
| ascvd errors after self-check | 3 | 3 |
| tokens per patient (mean) | ~63k | ~36k |

The tool fixes worked for the facts they targeted. New error types:

1. **Over-inclusive ASCVD**: the model, now reading the whole diagnosis list, cited hypertensive heart or
   kidney disease (I120, I130), heart failure (I5022, 42833), arrhythmia, cardiomyopathy and even an
   aortic valve replacement (02RF08Z) as ASCVD. The verifier rejected the codes, so these were deferred.
2. **Overriding the guideline tool**: twice the model submitted "indicated" although
   check_statin_guideline returned not_indicated (an 80-year-old) or insufficient_data.
3. **Labs older than 365 days**: the "invented" values in test 1 (LDL 70 / 199 / 26, LDL 146 / 228 / 40)
   reappeared identically, so they are real results outside the window, not hallucinations.
4. **Order timing**: a simvastatin order stopped 74 hours before discharge was read as on_statin.
5. **Verifier false positive**: codes cited for facts set to false (e.g. former-smoker V1582 with
   smoker = false) were flagged, which deferred two otherwise acceptable answers.
6. **Reference gap found by the model**: for 10022880 the model cited V1254 (personal history of TIA /
   cerebral infarction) as ASCVD. That is clinically right and was missing from the reference code set.

Changes: ASCVD code set adds V1254 / Z8673 (labels: indicated 4 -> 5, insufficient_data 27 -> 26; only
10022880 changes); labs and BP rows carry within_365_days; the prompt lists what is NOT ascvd, requires
the exact category from check_statin_guideline, and evidence codes only for true facts; the verifier
checks cited codes only for facts set to true.
