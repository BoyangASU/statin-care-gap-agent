# First Demo baseline: Qwen3-8B, 68 patients, k = 3 (run qwen_k3_v3)

Prompt and tools as of commit 7bacd8e. Sol GPU node, vLLM, temperature 0.7, tau = 0.8.
Labels: 28 on_statin, 26 insufficient_data, 6 contraindicated, 5 indicated, 3 not_indicated.

| configuration | accuracy (all) | coverage | accuracy (automated) | wrong automated | deferred |
|---|---|---|---|---|---|
| single pass | 0.765 | 1.00 | 0.765 | 16 | 0 |
| + self-check | 0.838 | 0.82 | 0.893 | 6 | 12 |
| + self-consistency + deferral | 0.853 | 0.69 | 0.894 | 5 | 21 |

Paired exact McNemar, single pass vs full pipeline: 11 errors fixed, 0 introduced, p = 0.001.
95% bootstrap CI for accuracy (automated), full pipeline: 0.80 to 0.98.

**Development vs held-out.** The prompt was tuned on 10 patients (smoke tests 1 to 3). On the other 58:
single pass 0.759; full pipeline accuracy (automated) 0.881 at coverage 0.72, 5 wrong automated.
All 5 automated errors are in the held-out 58.

## Remaining errors (10 of 68 final decisions wrong; 5 automated)

- **Contraindicated missed (6/6 wrong; 4 automated).** All six had cirrhosis or liver failure on the
  index admission (5712, 5715, K7030/K7031, K7201, K7290, K766) or rhabdomyolysis (72888). The model
  saw the codes in list_diagnoses but did not treat liver disease as "statin_intolerance": the field
  name suggests a past reaction to a statin. Self-consistency cannot catch this (3/3 samples agree) and
  the verifier does not look for missed facts by design. One patient (cirrhosis, prior MI) was
  automatically labelled "indicated": a statin recommended to a patient with decompensated liver disease.
- **Missed ASCVD (1 automated).** I2510 was the last row of a 12-row diagnosis list (older admission).
- **Stale statin order (1, deferred).** Same patient as in all smoke tests; the verifier catches it.
- **not_indicated read as indicated (2, deferred, 2/3 agreement).**

Clinical caveat on the reference: it counts any alcoholic cirrhosis (K70.3x) on the index admission
as a contraindication. Compensated cirrhosis is not a contraindication in current practice; the
definition should be reviewed with a clinician.

Tokens: 7.9 M in total; per episode median 18.7k, mean 29k, max 161k; median 11 tool calls.

## Change after this run

The prompt now defines statin_intolerance as any reason not to start a statin and names the liver codes
with their titles. Because this change was made after looking at held-out errors, the Demo is now a
development set as a whole; the next clean test needs patients the prompt has not been tuned on
(a sample from full MIMIC-IV, run on Sol only).
