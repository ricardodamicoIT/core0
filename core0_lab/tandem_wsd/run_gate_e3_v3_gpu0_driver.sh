#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stage-isolated GPU 0 driver for Core 0 Gate E3-v3 Silicon Evaluation.
# Runs each stage in a fresh Python process (0 ROCm allocator fragmentation,
# num_alloc_retries == 0) with hard America/New_York 21:45 EST curfew deadline.
set -euo pipefail

ulimit -c 0 || true
export HSA_ENABLE_COREDUMP=0
export ROCR_VISIBLE_DEVICES=0
export HIP_VISIBLE_DEVICES=0

DATA_DIR="/srv/ai/caches/tmp/core0_gate_e3_v3_data"
WORK_DIR="/srv/ai/caches/tmp/gate_e3_v3_silicon_work"
CANON_LUT="/workspace/core0_lab/tokenizer_64k/code_safe_canonical_lut.bin"
OUT_JSON="/workspace/core0_lab/tandem_wsd/gate_e3_v3_silicon_results.json"

DEADLINE_EPOCH="$(python3 -c 'from datetime import datetime; from zoneinfo import ZoneInfo; dt = datetime(2026, 12, 29, 21, 45, 0, tzinfo=ZoneInfo("America/New_York")); print(int(dt.timestamp()))')"
echo "[driver] Hard curfew deadline_epoch=${DEADLINE_EPOCH} (2026-12-29 21:45:00 EST)"
echo "[driver] Current UTC: $(date -u '+%Y-%m-%d %H:%M:%S UTC') | Current epoch: $(date +%s)"

CHILD_PID=""
forward_sig() {
    echo "[driver] Caught signal; forwarding SIGTERM to child ${CHILD_PID}..."
    if [[ -n "${CHILD_PID}" ]]; then
        kill -TERM "${CHILD_PID}" 2>/dev/null || true
        wait "${CHILD_PID}" || true
    fi
    exit 0
}
trap forward_sig TERM INT

run_stage() {
    local stage="$1"
    local expected_artifact="$2"
    shift 2
    echo "=================================================================="
    echo "[driver] Starting stage=${stage} at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "=================================================================="
    python3 -u /workspace/core0_lab/tandem_wsd/run_gate_e3_v3.py \
        --preset l0_proxy_r9700_gate \
        --data-dir "${DATA_DIR}" \
        --canon-lut "${CANON_LUT}" \
        --work-dir "${WORK_DIR}" \
        --out-json "${OUT_JSON}" \
        --deadline-epoch "${DEADLINE_EPOCH}" \
        --only-stage "${stage}" \
        --log-every 50 \
        "$@" &
    CHILD_PID=$!
    wait "${CHILD_PID}"
    local rc=$?
    CHILD_PID=""
    if [[ ${rc} -ne 0 ]]; then
        echo "[driver] ERROR: stage=${stage} exited with rc=${rc}" >&2
        exit ${rc}
    fi
    if [[ -n "${expected_artifact}" && ! -f "${expected_artifact}" ]]; then
        echo "[driver] Stage ${stage} paused cleanly before completion (deadline/SIGTERM); preserving checkpoints!"
        exit 0
    fi
}

mkdir -p "${WORK_DIR}"

if [[ ! -f "${WORK_DIR}/foundation_meta.json" ]]; then
    run_stage foundation "${WORK_DIR}/foundation_meta.json" --keep-ckpts
else
    echo "[driver] Skipping completed stage: foundation"
fi

for arm in arm_a_posthoc arm_b_tandem_starter arm_c_full_v31; do
    if [[ ! -f "${WORK_DIR}/${arm}_stage.json" ]]; then
        run_stage "${arm}" "${WORK_DIR}/${arm}_stage.json"
    else
        echo "[driver] Skipping completed stage: ${arm}"
    fi
done

run_stage finalize "${OUT_JSON}"
echo "[driver] ALL STAGES COMPLETE! Results saved to ${OUT_JSON}"
