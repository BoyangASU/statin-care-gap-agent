# MIMIC-IV port (Phase 1, work in progress)

This folder ports the statin care-gap agent from Synthea to MIMIC-IV. The
Synthea version under `src/statin_agent/` is unchanged.

The folder is self-contained: the prototype's guideline rules and metrics are
copied in (`guideline.py`, `evaluation.py`), so `mimic/` runs without `src/`.
Run every command from the folder that contains `mimic/`. Dependencies:
Python 3.10+, `duckdb`, `pandas`, `numpy`, `pytest` (and `vllm` on the GPU node
for the LLM backend).

Phase-1 has two tasks (draft):

- Task A, patient-level screening (main): for a patient at an index date,
  use all earlier records (every prior admission, inpatient and outpatient
  labs, outpatient blood pressure) to fill the prototype's 14 facts and apply
  the prototype's rules unchanged (6 categories, PCE risk). This is the
  longitudinal-EHR setting closest to the Synthea prototype.
- Task B, statin at discharge after an ASCVD admission: a standard quality
  measure with clear rules, used for strict evaluation.

Status: data loading, descriptive statistics, and the task-A record-review
agent (tools, reference labels, verifier, prompt, pipeline) are in place and
run end to end with the scripted backend. The LLM backend has not yet been run
on MIMIC (needs a GPU for local Qwen3-8B).

## Files

| file | what it does |
|---|---|
| `db.py` | Loads MIMIC-IV `hosp` CSVs (Demo 2.2 or full 3.1) into DuckDB with explicit column types, large tables sorted by patient or admission; adds view `admissions_x` (age at admission, length of stay). |
| `datasets.py` | `MIMIC_DATASET=demo/full`: default paths, and the credentialed-data checks (no remote server, no per-patient printing). |
| `codes.py` | Draft code sets: ASCVD ICD-9/10 diagnoses, CABG/PCI procedures, candidate "justified no statin" diagnoses, lab itemids, statin name matcher. `python -m mimic.codes --db ...` audits every prefix against the ICD dictionaries. |
| `describe.py` | One row per admission with ASCVD flags, statin exposure and candidate reasons; prints a Markdown summary and a draft category split. |
| `patient_level.py` | Task A: one row per patient at the index date, classified with `guideline.classify`; runs several lab/BP lookback windows. |
| `agent/record.py` | `MimicRecord`: one patient, nothing after the index admission's discharge. Reference facts (`reference_facts`) and index-admission selection. |
| `agent/tools.py` | The agent's 8 record tools plus the prototype's two calculator tools and `submit_decision` (with `evidence_codes`). |
| `agent/prompts.py` | System prompt with the MIMIC rules (timing of orders, 365-day window, ICD-9/10 code lists). |
| `agent/verifier.py` | Self-check: the four numbers, on_statin, cited codes exist and fit, diagnoses reviewed, category follows from facts. |
| `agent/backend.py` | OpenAI-compatible loop for a local vLLM server; refuses non-local servers unless `--allow-remote` (Demo only). |
| `agent/simulated.py` | Scripted agent with injected MIMIC-style mistakes, to test the harness without a GPU. |
| `agent/pipeline.py` | k samples, verify, one retry, majority vote, deferral (same logic as the prototype). |
| `build_labels.py`, `run_agent.py`, `evaluate.py` | Labels, runs, and the prototype's metrics on MIMIC. |
| `guideline.py`, `evaluation.py` | Copies of the prototype's rules (6 categories, PCE) and metrics; a test checks the rules copy is identical when `src/` is present. |
| `scripts/` | `thunder_server.sh` (start Qwen on a rented GPU), `sol_connect.sh`, `run_qwen.sh` (run and evaluate from Sol). Demo only. |
| `offline/` | Offline RL for learned deferral: `dataset.py` turns a k-sample run into one row per patient (features, correct/severe, rewards); `baselines.py` compares deferral rules by risk-coverage. `paired_test.py`: paired bootstrap and exact McNemar tests between deployed policies, also at matched coverage and across cross-validation splits; `learning_curve.py`: the critic's advantage over the fixed rule as its training data grow; `gate_table.py`: the 2 × 2 × 3 count table (fixed rule × critic × outcome) behind the page's hand-off animation. |
| `showcase.py`, `showcase_template.html` | Build the public page `docs/index.html`: aggregate tables from the full run, replays from the open Demo only. `python -m mimic.showcase --full-run qwen_k5_n5000`. For the learned interview policy it recomputes, from the saved q-model and the logged states, what the policy saw at each step (and checks that this reproduces the logged action). |
| `scripts/render_gifs.py` | Render the page's animations to `docs/media/` (`gate.gif`, `learn.gif`, `interview.gif`) with headless Chromium; needs `playwright` and `Pillow`. |
| `conversation/`, `run_interviews.py` | Step 2, the conversation agent: simulated patients (local Qwen) hold what the record misses; the interviewer asks. A discrete question-selection policy (ask_all, value of information, random, or learned offline by distributional fitted Q iteration with a PCBF barrier on P(severe)) decides what to ask; the frozen LLM phrases questions and extracts answers. |
| `tests/` | `test_codes.py` (no data); `test_agent.py` (set `MIMIC_DEMO_DB` to run the data tests). |
| `docs/demo_summary.md` | Output of `describe.py` (task B) on MIMIC-IV Demo 2.2 (public, ODbL). |
| `docs/demo_patient_level.md` | Output of `patient_level.py` (task A) on the Demo. |

## Run on Sol (CPU only, login node is fine for the Demo)

First time: download only the `mimic/` folder (sparse checkout).

```bash
cd ~
git clone --filter=blob:none --no-checkout --branch claude/project-thread-e5bipv \
    https://github.com/BoyangASU/statin-care-gap-agent.git statin-mimic
cd statin-mimic
git sparse-checkout set mimic
git checkout claude/project-thread-e5bipv
ls            # only mimic/ (plus top-level files such as README.md)
```

Later updates: `cd ~/statin-mimic && git pull`.

```bash
cd ~/statin-mimic
source /scratch/$USER/venvs/statin/bin/activate
mkdir -p data

# 1. Load the Demo hosp tables (about 5 seconds)
python -m mimic.db --hosp-dir /scratch/$USER/mimic-iv-demo/hosp --db data/mimic_demo.duckdb

# 2. Check that every code prefix exists in the ICD dictionaries (expect no "NO MATCH" lines)
python -m mimic.codes --db data/mimic_demo.duckdb | grep "NO MATCH"

# 3. Descriptive statistics
python -m mimic.describe --db data/mimic_demo.duckdb --out-dir results_mimic/describe

# 4. Patient-level screening (task A)
python -m mimic.patient_level --db data/mimic_demo.duckdb --out-dir results_mimic/patient_level

# 5. Unit tests (the data tests run when MIMIC_DEMO_DB is set)
MIMIC_DEMO_DB=data/mimic_demo.duckdb python -m pytest -q mimic/tests

# 6. Record-review agent, harness test with the scripted backend (CPU)
python -m mimic.build_labels --db data/mimic_demo.duckdb --out-dir results_mimic/demo
python -m mimic.run_agent --db data/mimic_demo.duckdb --labels-dir results_mimic/demo --backend simulated --n 100
python -m mimic.evaluate --labels-dir results_mimic/demo --run simulated_n68_k3 --bootstrap 2000
```

### With local Qwen3-8B (when a GPU is free; do not use the GPUs reserved for other experiments)

On a GPU node, in one terminal:

```bash
module load cuda-13.0.1-gcc-13.2.0
source /scratch/$USER/venvs/statin/bin/activate
vllm serve Qwen/Qwen3-8B --served-model-name qwen3-8b --enable-auto-tool-choice \
    --tool-call-parser hermes --max-model-len 32768 --port 8000
```

In a second terminal on the same node:

```bash
cd ~/statin-mimic && source /scratch/$USER/venvs/statin/bin/activate
export OPENAI_API_KEY=EMPTY
# smoke test: 10 patients, 1 sample each
python -m mimic.run_agent --db data/mimic_demo.duckdb --labels-dir results_mimic/demo --backend openai \
    --base-url http://localhost:8000/v1 --model qwen3-8b --n 10 --k 1 --run-name qwen_smoke
python -m mimic.evaluate --labels-dir results_mimic/demo --run qwen_smoke
# full Demo run (68 patients, k=3)
python -m mimic.run_agent --db data/mimic_demo.duckdb --labels-dir results_mimic/demo --backend openai \
    --base-url http://localhost:8000/v1 --model qwen3-8b --n 100 --k 3 --workers 4 --run-name qwen_k3
python -m mimic.evaluate --labels-dir results_mimic/demo --run qwen_k3 --bootstrap 2000
```

### Repeated runs on a Sol GPU node (several A100s): seeds and confidence intervals

```bash
# on the GPU node (e.g. sg046), inside tmux
cd ~/statin-mimic
bash mimic/scripts/sol_vllm.sh start          # one Qwen3-8B server per GPU, 127.0.0.1:8001, 8002, ...
bash mimic/scripts/conv_seeds_all.sh start    # 10 seeds split over the GPUs, one tmux "lane" per GPU
bash mimic/scripts/conv_seeds_all.sh status   # progress; safe to start again after a crash (finished runs are kept)
bash mimic/scripts/conv_seeds_all.sh pack     # tables + fig12_seeds + ~/seeds_results.tgz (with interviews.jsonl)
bash mimic/scripts/sol_vllm.sh stop           # free the GPUs
```

A seed is a new random-exploration log, new learned policies and a new LLM run of every method on the same
35 scenarios (`run_interviews --policy-seed`; `--seed` would change the scenarios). Summary:
`python -m mimic.conversation.seeds_summary`. Dry run on CPU: `BACKEND=scripted SEEDS="1 2" bash mimic/scripts/conv_seeds.sh`.

### With a rented GPU (Thunder Compute), MIMIC-IV Demo only

Code, data and results stay on Sol; the rented machine only serves Qwen. Credentialed MIMIC-IV
must not go through it.

```bash
# On Sol, first time on a new Thunder machine
tnr create --gpu a6000 --num-gpus 1 --vcpus 8 --template base --disk 100
tnr connect 0
# now on Thunder
curl -fsSL https://raw.githubusercontent.com/BoyangASU/statin-care-gap-agent/claude/project-thread-e5bipv/mimic/scripts/thunder_server.sh -o ~/thunder_server.sh
bash ~/thunder_server.sh          # installs vLLM once, asks for the key from Sol once, starts Qwen
exit
# back on Sol
cd ~/statin-mimic && git pull
bash mimic/scripts/run_qwen.sh qwen_smoke2                    # 10 patients, k=1, then evaluate
bash mimic/scripts/run_qwen.sh qwen_k3 --n 100 --k 3 --workers 4
tnr delete 0                      # stop billing when done
```

`mimic/scripts/sol_connect.sh` (sourced by `run_qwen.sh`) keeps the key in `~/.vllm_key`, finds the
instance URL with `tnr ports list`, forwards port 8000 and checks the connection. Running
`thunder_server.sh` again is safe: it restarts a stuck or suspended server.

The backend only talks to a local server (localhost or a bare node name such
as `sg017`). That is required for credentialed MIMIC-IV.

`--hosp-dir` accepts either the `hosp` folder or its parent. For the full
MIMIC-IV, point it at the full `hosp` folder and use a different `--db`
(e.g. `/scratch/$USER/mimic/mimic_iv.duckdb`); `labevents` is large, so run
that on a compute node.

## Full MIMIC-IV 3.1 (credentialed), on Sol only

`MIMIC_DATASET=full` switches every command's default `--db` to `/scratch/$USER/mimic/mimic_iv.duckdb`
and `--labels-dir` to `results_mimic/full` (override with `MIMIC_FULL_DB`, `MIMIC_FULL_RESULTS`, or the
flags themselves). Without it everything stays on the Demo, as before.

```bash
cd ~/statin-mimic
# 1. Database, statistics and labels on a CPU node (~1-3 h). Log: mimic_full_build_<job>.log (counts only)
sbatch mimic/scripts/full_build.sbatch                       # verify db codes describe patient_level labels
STEPS="labels" SAMPLE=5000 sbatch mimic/scripts/full_build.sbatch    # redo one step

# 2. Agent with local Qwen on a Sol GPU node (never Thunder)
export MIMIC_DATASET=full OPENAI_API_KEY=EMPTY
bash mimic/scripts/sol_vllm.sh start
python -m mimic.run_agent --backend openai --base-url http://127.0.0.1:8001/v1 --model qwen3-8b \
    --n 1000 --k 5 --workers 16 --run-name qwen_k5_n1000
python -m mimic.evaluate --run qwen_k5_n1000 --bootstrap 2000

# 3. Conversation experiments on full-data scenarios
MIMIC_DATASET=full bash mimic/scripts/conv_seeds_all.sh start
```

What changes with credentialed data:

- `build_labels` writes `dataset.json` (credentialed or not) into the labels folder; `run_agent` and
  `run_interviews` read it and refuse `--allow-remote`. `run_qwen.sh` and `run_interviews.sh` (Thunder)
  refuse to start unless `MIMIC_DATASET` is `demo`.
- Nothing per patient is printed: progress lines carry counts only, error details go to `errors.log`
  in the run folder, and `conv_seeds_all.sh pack` does not pack transcripts.
- The database file and everything the build job writes are owner-only (`chmod 600` / `umask 077`).
- `--sample N` labels N random patients of the eligible cohort (`cohort.json` keeps the cohort size,
  seed and label counts); `--check-sql` compares every fact with `patient_level.py`'s SQL.
- Large tables are stored sorted by `subject_id` or `hadm_id`, so reading one patient touches few
  row groups.

## Data rules

- MIMIC-IV Demo (100 patients, ODbL) can be shared and debugged with any tool.
- Credentialed MIMIC-IV: never send records to external LLM APIs; only local
  models. `describe.py` prints aggregate counts only, and the per-admission
  CSV it writes (`results_mimic/`, git-ignored) must stay on Sol.

## Known limitations of the structured data

- Discharge medications are only in discharge notes (MIMIC-IV-Note, separate
  DUA). "Statin at discharge" here is a proxy: a statin order still active in
  the last 24 h of the stay, or a statin dose given in the last 48 h.
- There is no allergy table; statin intolerance has to come from ICD codes,
  lab values, or (later) notes.
- Some prescription rows have `stoptime` before `starttime`, or start after
  discharge (orders discontinued right away). The discharge proxy requires
  `starttime <= dischtime`.
- `labevents.hadm_id` is NULL for outpatient labs, so labs are joined by
  `subject_id` and time window.

## Offline RL (learned deferral)

```bash
python -m mimic.offline.dataset   --labels-dir results_mimic/demo --run qwen_k3_v4
python -m mimic.offline.baselines --labels-dir results_mimic/demo --run qwen_k3_v4
# on the full run (Sol): significance and learning curve, aggregate output only
MIMIC_DATASET=full python -m mimic.offline.paired_test    --run qwen_k5_n5000 --boot 10000 --fold-seeds 10
MIMIC_DATASET=full python -m mimic.offline.learning_curve --run qwen_k5_n5000 --sizes 100 250 500 1000 2000 4000
MIMIC_DATASET=full python -m mimic.offline.gate_table     --run qwen_k5_n5000
```

The page animates these results; `python mimic/scripts/render_gifs.py docs/index.html docs/media` turns the
animations into GIFs:

| hand-off gate (full MIMIC-IV, counts only) | critic learning (full MIMIC-IV) | interview policy (open Demo) |
|---|---|---|
| ![gate](../docs/media/gate.gif) | ![learn](../docs/media/learn.gif) | ![interview](../docs/media/interview.gif) |

Writes `offline_dataset.csv`, `offline_baselines.csv`, `offline_policies.csv` and `offline_risk_coverage.csv`
into the run folder. Methods: fixed rule, rule with "material" verifier failures only, agreement, verifier,
logistic, gradient boosting (needs scikit-learn), distributional critic, critic + probabilistic barrier
(PCBF), oracle.
With fewer than 200 patients the learned rules are only a pipeline check; the real dataset is about
1,000 full MIMIC-IV patients at k=5, run on Sol only.

## Conversation agent (step 2): question selection as RL

Records miss things a clinician learns by asking (outside labs, a stopped statin, a past side effect,
smoking). Scenarios come from MIMIC patient-level facts; `outside_labs` starts from real insufficient_data
patients, with simulated lab values copied from another patient. The LLM stays frozen; what to ask is a
policy over {statin_use, side_effects, outside_labs, blood_pressure, smoking, stop}, with reward
+1 correct / -5 wrong / -20 severe, minus 0.05 per question.

```bash
python -m mimic.run_interviews --backend scripted --policy voi                       # harness check, no model
python -m mimic.run_interviews --base-url http://localhost:8000/v1 --interviewer free --run-name conv_free
python -m mimic.run_interviews --base-url http://localhost:8000/v1 --policy ask_all --run-name conv_ask_all
python -m mimic.run_interviews --base-url http://localhost:8000/v1 --policy voi --run-name conv_voi
python -m mimic.run_interviews --base-url http://localhost:8000/v1 --policy random --repeats 5 --run-name conv_random
python -m mimic.conversation.offline_q --steps results_mimic/demo/interviews/conv_random/steps.csv
python -m mimic.run_interviews --base-url http://localhost:8000/v1 --policy fqi \
    --q-model results_mimic/demo/interviews/conv_random/q_model.json --run-name conv_fqi
```
