#!/usr/bin/env bash
#SBATCH --job-name=mimic_full_build
#SBATCH --partition=htc
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=%x_%j.log
# Build the full MIMIC-IV database and the reference labels on a CPU node (no GPU needed).
# Submit from the repository root (the log is written there; it holds aggregate counts only):
#   sbatch mimic/scripts/full_build.sbatch
#   STEPS="labels" SAMPLE=5000 sbatch mimic/scripts/full_build.sbatch     (only some steps)
#
# Steps (default: all, in this order):
#   verify         SHA256 of the hosp files the pipeline loads (stops on any mismatch)
#   db             hosp CSVs -> DuckDB at $MIMIC_FULL_DB (default /scratch/$USER/mimic/mimic_iv.duckdb)
#   codes          every ICD prefix in mimic/codes.py exists in the ICD dictionaries
#   describe       admission-level statistics (task B)        -> results_mimic/full/describe
#   patient_level  cohort-level category split (task A, SQL)  -> results_mimic/full/patient_level
#   labels         reference labels for a random sample of SAMPLE patients (default 5000), with the
#                  SQL cross-check                            -> results_mimic/full/labels.csv
# Options: HOSP (raw hosp folder), SAMPLE, SEED (default 0), STEPS.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/statin-mimic}"
# shellcheck disable=SC1091
source "/scratch/$USER/venvs/statin/bin/activate"
export MIMIC_DATASET=full
umask 077                                    # everything written here is credentialed: owner only

HOSP=${HOSP:-$HOME/data/mimic/physionet.org/files/mimiciv/3.1/hosp}
DB=$(python -c "from mimic.datasets import default_db; print(default_db())")
STEPS=${STEPS:-"verify db codes describe patient_level labels"}
SAMPLE=${SAMPLE:-5000}
SEED=${SEED:-0}
THREADS=${SLURM_CPUS_PER_TASK:-16}
mkdir -p "$(dirname "$DB")" && chmod 700 "$(dirname "$DB")"
echo "host $(hostname), $(date '+%F %T'), steps: $STEPS"
step() { [[ " $STEPS " == *" $1 "* ]]; }

if step verify; then
    echo "=== verify ($(date +%T))"
    tables=$(python -c "from mimic.db import TABLES; print(' '.join(TABLES))")
    bad=0
    for t in $tables; do
        want=$(grep " hosp/$t.csv.gz$" "$HOSP/../SHA256SUMS.txt" | cut -d' ' -f1)
        got=$(sha256sum "$HOSP/$t.csv.gz" 2>/dev/null | cut -d' ' -f1 || true)
        if [ -n "$want" ] && [ "$want" = "$got" ]; then echo "  OK   $t"; else echo "  BAD  $t"; bad=1; fi
    done
    [ "$bad" = 0 ] || { echo "Some files are missing or incomplete; download them again (wget -c)."; exit 1; }
fi

if step db; then
    echo "=== db ($(date +%T))"
    rm -f "$DB" "$DB.wal"                     # start from an empty file (a failed run leaves a partial one)
    python -m mimic.db --hosp-dir "$HOSP" --db "$DB" --memory-limit 100GB --threads "$THREADS" \
        --temp-dir "$(dirname "$DB")/duckdb_tmp"
    rm -rf "$(dirname "$DB")/duckdb_tmp"
    ls -lh "$DB"
fi

if step codes; then
    echo "=== codes ($(date +%T))"
    python -m mimic.codes --db "$DB" > results_codes_audit.tmp
    echo "  prefixes with no match in the ICD dictionaries: $(grep -c 'NO MATCH' results_codes_audit.tmp || true)"
    grep 'NO MATCH' results_codes_audit.tmp || true
    rm -f results_codes_audit.tmp
fi

if step describe; then
    echo "=== describe ($(date +%T))"
    python -m mimic.describe --db "$DB"
fi

if step patient_level; then
    echo "=== patient_level ($(date +%T))"
    python -m mimic.patient_level --db "$DB"
fi

if step labels; then
    echo "=== labels ($(date +%T))"
    python -m mimic.build_labels --db "$DB" --sample "$SAMPLE" --seed "$SEED" --workers "$THREADS" --check-sql
fi
echo "=== all done ($(date '+%F %T'))"
