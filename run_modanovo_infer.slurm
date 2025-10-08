#!/bin/bash
#SBATCH --job-name=modanovo_inf
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

echo "[INFO] Host: $(hostname)"
nvidia-smi || true

# Feste Pfade
CKPT="/s/project/denovo-prosit/CASANOVO/casanovo_4.1_model_weights/casanovo_massivekb_v4_0_0.ckpt"
WORKDIR="/data/nasif12/home_if12/rotm/tmtPrep/Modanovo"
CONFIG="${WORKDIR}/modanovo/config.yaml"
OUTDIR="${WORKDIR}/output/predictions.mztab"
INPUT="${WORKDIR}/data_utils/example_data.mgf"

# Optional: conda aktivieren
# module load anaconda || true
source /data/nasif12/modules_if12/SL7/i12g/miniforge/24.9.0-0/etc/profile.d/conda.sh
# source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate modaNovoTMT-env
# Checks
[[ -f "${CONFIG}" ]] || { echo "[ERR] Config nicht gefunden: ${CONFIG}"; exit 1; }
[[ -f "${CKPT}"  ]]  || { echo "[ERR] Checkpoint nicht gefunden: ${CKPT}"; exit 1; }
[[ -r "${INPUT}" ]]  || { echo "[ERR] Eingabedatei nicht lesbar: ${INPUT}"; exit 1; }
[[ -w "${OUTDIR}" ]] || { echo "[ERR] OUTDIR nicht schreibbar: ${OUTDIR}"; exit 1; }

echo "[INFO] Input  : ${INPUT}"
echo "[INFO] Config : ${CONFIG}"
echo "[INFO] Weights: ${CKPT}"
echo "[INFO] Output : ${OUTDIR}"

# Inference
srun modanovo sequence "${INPUT}" -c "${CONFIG}" -m "${CKPT}" -o "${OUTDIR}"

echo "[DONE] Inference abgeschlossen."
