#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Dual-Audit Hardened Detached 2x R9700 ROCm Launcher for Core 0 Stage C3 (M3) WSD Training.
#
# Enforces AGENTS.md & Dual-Audit standing safety rules:
#   - Strictly detached `docker run -d` (immune to chat pauses / SSH disconnects).
#   - `--ulimit core=0:0`, `-e HSA_ENABLE_COREDUMP=0`, `--security-opt no-new-privileges:true`.
#   - Non-root `--user $(id -u):$(id -g)` with dynamically resolved numeric host GIDs for
#     `/dev/kfd` and `/dev/dri/renderD*` (avoids container `/etc/group` GID mismatch!).
#   - Passes `--require-gpu` (prevents silent CPU/gloo fallback) and on `--gpus 1` passes
#     `--expected-pci-bus-id 3` (GPU 1 0000:03:00.0) + `--grad-accum-steps 16` for exact
#     global batch-size invariance (131,072 tok/step)!
#   - DST-safe UTC epoch arithmetic for `--until-hhmm` in America/New_York minus 4m (240s).
#   - Worker-only SIGTERM on `stop` (`pkill -TERM -f '[r]un_core0_500m_m3\.py'`) so torchrun
#     never triggers torchelastic's hardcoded 30s SIGKILL mid-checkpoint!
#   - Read-only `/workspace:ro` mount + inductor cache off `/` (under checkpoints dir) +
#     pre-launch `< 85%` disk usage check on `/`, `/tmp`, `/srv/ai`.

set -euo pipefail

IMAGE="vllm-rocm-qwen4:gfx1201-fla"
WORKSPACE_DIR="/srv/ai/radiance-tests/inkling-official-586-development"
SHARD_DIR="/srv/ai/core0_m3_shards"
CKPT_DIR="/srv/ai/core0_m3_checkpoints"
CONTAINER_NAME=""
GPUS="2"
UNTIL_HHMM=""
SAFETY_MARGIN_SEC="240"
USE_COMPILE="0"
DRY_RUN="0"
PRESET="core0_500m"
ENGRAM_ROWS="524288"
SAVE_EVERY_MIN="30"
RENDER_NODE_1GPU="/dev/dri/renderD129"
EXPECTED_PCI_BUS_1GPU="3"
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage:
  run_m3_2gpu_driver.sh [start] [options] [-- <extra trainer args>]
  run_m3_2gpu_driver.sh stop [--container-name NAME] [--timeout SEC]
  run_m3_2gpu_driver.sh status [--container-name NAME]

Options (start):
  --until-hhmm HH:MM        Stop cleanly before next HH:MM America/New_York (minus 4m safety margin)
  --safety-margin-sec SEC   Safety margin before curfew in seconds (default: 240)
  --gpus 1|2                Number of R9700 GPUs (default: 2; 1 isolates GPU 1 renderD129 / PCI bus 3)
  --render-node PATH        Render node for --gpus 1 (default: /dev/dri/renderD129)
  --expected-pci-bus-id ID  PCI bus ID assertion for --gpus 1 (default: 3 -> 0000:03:00.0; -1 disables)
  --compile                 Enable in-place torch.compile on trunk blocks
  --preset NAME             Trainer preset (default: core0_500m)
  --engram-rows N           Arm F3 Tier-1 rows per head (default: 524288)
  --save-every-minutes M    Rolling atomic checkpoint interval (default: 30)
  --shard-dir PATH          Host shard directory (default: /srv/ai/core0_m3_shards)
  --checkpoint-dir PATH     Host checkpoint root (default: /srv/ai/core0_m3_checkpoints)
  --container-name NAME     Docker container name (default: core0-m3-train-2gpu or -1gpu)
  --dry-run                 Print exact docker command & deadline without launching
EOF
}

require_arg() {
    if [[ "$1" -lt 2 ]]; then
        echo "[m3_driver] ERROR: Option $2 requires a value." >&2
        usage >&2
        exit 2
    fi
}

compute_deadline_epoch() {
    local hhmm="$1"
    local margin="$2"
    local now_override="${M3_NOW_EPOCH_OVERRIDE:-}"
    python3 - "${hhmm}" "${margin}" "${now_override}" <<'PY'
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

hhmm = sys.argv[1].strip()
margin = int(sys.argv[2])
now_override = sys.argv[3].strip()
parts = hhmm.split(":")
if len(parts) != 2:
    raise SystemExit(f"Invalid --until-hhmm {hhmm!r}; expected HH:MM")
hh, mm = int(parts[0]), int(parts[1])
if not (0 <= hh <= 23 and 0 <= mm <= 59):
    raise SystemExit(f"Out-of-range --until-hhmm {hhmm!r}")
if margin < 0:
    raise SystemExit(f"Invalid negative safety margin: {margin}")

tz = ZoneInfo("America/New_York")
if now_override:
    now_utc = datetime.fromtimestamp(float(now_override), tz=timezone.utc)
else:
    now_utc = datetime.now(timezone.utc)
now_local = now_utc.astimezone(tz)


def resolve_local_wall_utc(base_date, hour: int, minute: int) -> datetime:
    """Resolve local wall-clock time to exact UTC instant, normalizing DST gaps cleanly."""
    cand = datetime(base_date.year, base_date.month, base_date.day, hour, minute, 0, tzinfo=tz, fold=0)
    roundtrip = cand.astimezone(timezone.utc).astimezone(tz)
    if (roundtrip.hour, roundtrip.minute) != (hour, minute):
        # Nonexistent spring-forward gap (e.g. 02:30): advance to first valid local instant (03:00 EDT)
        cand = roundtrip
    return cand.astimezone(timezone.utc)


target_utc = resolve_local_wall_utc(now_local.date(), hh, mm)
if target_utc.timestamp() <= now_utc.timestamp() + margin + 30:
    target_utc = resolve_local_wall_utc(now_local.date() + timedelta(days=1), hh, mm)

# Strictly subtract margin in UTC seconds so DST transitions NEVER shift the deadline by +-60m!
deadline_utc = target_utc - timedelta(seconds=margin)
deadline_local = deadline_utc.astimezone(tz)
target_local = target_utc.astimezone(tz)
print(f"{int(deadline_utc.timestamp())}|{deadline_local.isoformat()}|{target_local.isoformat()}")
PY
}

resolve_device_gid() {
    local dev_path="$1"
    local fallback_gid="$2"
    if [[ -e "${dev_path}" ]]; then
        stat -c '%g' "${dev_path}"
    else
        echo "${fallback_gid}"
    fi
}

check_disk_headroom() {
    local mount_path="$1"
    if [[ ! -e "${mount_path}" ]]; then
        return 0
    fi
    local pct
    pct="$(df -P "${mount_path}" | awk 'NR==2 {gsub(/%/, "", $5); print $5}')"
    if [[ -n "${pct}" && "${pct}" -ge 85 ]]; then
        echo "[m3_driver] ERROR: Disk usage on ${mount_path} is ${pct}% (>= 85% limit per AGENTS.md)! Clean up first." >&2
        exit 1
    fi
}

SUBCMD="start"
if [[ $# -gt 0 ]]; then
    case "$1" in
        start|stop|status)
            SUBCMD="$1"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
    esac
fi

STOP_TIMEOUT="300"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --until-hhmm)
            require_arg $# "$1"
            UNTIL_HHMM="$2"
            shift 2
            ;;
        --safety-margin-sec)
            require_arg $# "$1"
            SAFETY_MARGIN_SEC="$2"
            shift 2
            ;;
        --gpus)
            require_arg $# "$1"
            GPUS="$2"
            shift 2
            ;;
        --render-node)
            require_arg $# "$1"
            RENDER_NODE_1GPU="$2"
            shift 2
            ;;
        --expected-pci-bus-id)
            require_arg $# "$1"
            EXPECTED_PCI_BUS_1GPU="$2"
            shift 2
            ;;
        --compile)
            USE_COMPILE="1"
            shift
            ;;
        --preset)
            require_arg $# "$1"
            PRESET="$2"
            shift 2
            ;;
        --engram-rows)
            require_arg $# "$1"
            ENGRAM_ROWS="$2"
            shift 2
            ;;
        --save-every-minutes)
            require_arg $# "$1"
            SAVE_EVERY_MIN="$2"
            shift 2
            ;;
        --shard-dir)
            require_arg $# "$1"
            SHARD_DIR="$2"
            shift 2
            ;;
        --checkpoint-dir)
            require_arg $# "$1"
            CKPT_DIR="$2"
            shift 2
            ;;
        --container-name)
            require_arg $# "$1"
            CONTAINER_NAME="$2"
            shift 2
            ;;
        --timeout)
            require_arg $# "$1"
            STOP_TIMEOUT="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN="1"
            shift
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[m3_driver] Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${CONTAINER_NAME}" ]]; then
    CONTAINER_NAME="core0-m3-train-${GPUS}gpu"
fi

if [[ "${SUBCMD}" == "status" ]]; then
    if docker ps -a --format '{{.Names}}' | grep -Fxq -- "${CONTAINER_NAME}"; then
        docker ps -a --filter "name=^/${CONTAINER_NAME}$" --format "table {{.Names}}\t{{.Status}}\t{{.RunningFor}}"
        docker logs --tail 25 "${CONTAINER_NAME}" || true
    else
        echo "[m3_driver] Container ${CONTAINER_NAME} does not exist."
    fi
    exit 0
fi

if [[ "${SUBCMD}" == "stop" ]]; then
    if ! docker ps --format '{{.Names}}' | grep -Fxq -- "${CONTAINER_NAME}"; then
        echo "[m3_driver] Container ${CONTAINER_NAME} is not running."
        exit 0
    fi
    echo "[m3_driver] Sending graceful worker-only SIGTERM to children of PID 1 inside ${CONTAINER_NAME}..."
    # Signal ONLY direct worker children of PID 1 (torchrun) via `pkill -TERM -P 1` so
    # torchrun itself (whose argv also contains run_core0_500m_m3.py!) is NEVER signaled.
    if ! docker exec "${CONTAINER_NAME}" bash -lc "pkill -TERM -P 1"; then
        echo "[m3_driver] WARNING: pkill -P 1 did not match active worker process; checking container state..." >&2
    fi
    echo "[m3_driver] Waiting up to ${STOP_TIMEOUT}s for clean checkpoint flush and exit 0..."
    elapsed=0
    while docker ps --format '{{.Names}}' | grep -Fxq -- "${CONTAINER_NAME}"; do
        if [[ "${elapsed}" -ge "${STOP_TIMEOUT}" ]]; then
            echo "[m3_driver] ERROR: Timed out after ${STOP_TIMEOUT}s waiting for ${CONTAINER_NAME} to exit!" >&2
            docker logs --tail 40 "${CONTAINER_NAME}" || true
            exit 1
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done
    exit_code="$(docker inspect -f '{{.State.ExitCode}}' "${CONTAINER_NAME}")"
    docker logs --tail 30 "${CONTAINER_NAME}" || true
    echo "[m3_driver] Container ${CONTAINER_NAME} exited with code=${exit_code}."
    if [[ "${exit_code}" == "0" ]]; then
        docker rm "${CONTAINER_NAME}" >/dev/null 2>&1 || true
        exit 0
    fi
    exit "${exit_code}"
fi

# SUBCMD == start
if [[ "${GPUS}" != "1" && "${GPUS}" != "2" ]]; then
    echo "[m3_driver] ERROR: --gpus must be 1 or 2, got ${GPUS}" >&2
    exit 2
fi

DEADLINE_ARGS=()
if [[ -n "${UNTIL_HHMM}" ]]; then
    DEADLINE_LINE="$(compute_deadline_epoch "${UNTIL_HHMM}" "${SAFETY_MARGIN_SEC}")"
    IFS='|' read -r DEADLINE_EPOCH DEADLINE_ISO TARGET_ISO <<< "${DEADLINE_LINE}"
    if [[ -z "${DEADLINE_EPOCH}" || ! "${DEADLINE_EPOCH}" =~ ^[0-9]+$ ]]; then
        echo "[m3_driver] ERROR: Failed to compute valid numeric deadline epoch from --until-hhmm ${UNTIL_HHMM}" >&2
        exit 1
    fi
    echo "[m3_driver] Curfew target: ${TARGET_ISO} | Effective deadline (minus ${SAFETY_MARGIN_SEC}s): ${DEADLINE_ISO} (epoch=${DEADLINE_EPOCH})"
    DEADLINE_ARGS=(--deadline-epoch "${DEADLINE_EPOCH}")
fi

# Carbon B P0-1: Resolve exact host numeric GIDs for /dev/kfd and render nodes!
KFD_GID="$(resolve_device_gid /dev/kfd 990)"
RENDER_GID="$(resolve_device_gid "${RENDER_NODE_1GPU}" 990)"
VIDEO_GID="$(getent group video 2>/dev/null | cut -d: -f3 || echo 44)"
GROUP_FLAGS=(--group-add "${VIDEO_GID}" --group-add "${KFD_GID}")
if [[ "${RENDER_GID}" != "${KFD_GID}" && "${RENDER_GID}" != "${VIDEO_GID}" ]]; then
    GROUP_FLAGS+=(--group-add "${RENDER_GID}")
fi

DEVICE_FLAGS=(--device=/dev/kfd)
ENV_FLAGS=(
    -e HSA_ENABLE_COREDUMP=0
    -e HOME=/tmp
    -e PYTHONDONTWRITEBYTECODE=1
    -e TORCHINDUCTOR_CACHE_DIR=/srv/ai/core0_m3_checkpoints/.inductor_cache
    -e TOKENIZERS_PARALLELISM=false
    -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    -e NCCL_P2P_DISABLE=1
)

TRAIN_CMD=(
    torchrun
    --standalone
    --nnodes=1
    --nproc_per_node="${GPUS}"
    --shutdown-timeout 300
    /workspace/core0_lab/m3_train/run_core0_500m_m3.py
    --preset "${PRESET}"
    --require-gpu
    --shard-dir /srv/ai/core0_m3_shards
    --checkpoint-dir /srv/ai/core0_m3_checkpoints
    --canon-lut /workspace/core0_lab/tokenizer_64k/code_safe_canonical_lut.bin
    --engram-rows-per-head "${ENGRAM_ROWS}"
    --save-every-minutes "${SAVE_EVERY_MIN}"
)

if [[ "${GPUS}" == "2" ]]; then
    DEVICE_FLAGS+=(--device=/dev/dri/renderD128 --device=/dev/dri/renderD129)
    ENV_FLAGS+=(-e ROCR_VISIBLE_DEVICES=0,1 -e HIP_VISIBLE_DEVICES=0,1)
else
    # Carbon B P1-10 & Ergo P1-10: Isolate GPU 1 (renderD129, PCI bus 3) and double
    # grad_accum_steps to 16 so global batch size stays invariant at 131,072 tok/step!
    DEVICE_FLAGS+=(--device="${RENDER_NODE_1GPU}")
    ENV_FLAGS+=(-e ROCR_VISIBLE_DEVICES=0 -e HIP_VISIBLE_DEVICES=0)
    if [[ "${EXPECTED_PCI_BUS_1GPU}" -ge 0 ]]; then
        TRAIN_CMD+=(--expected-pci-bus-id "${EXPECTED_PCI_BUS_1GPU}")
    fi
    has_ga="0"
    for a in "${EXTRA_ARGS[@]}"; do
        if [[ "${a}" == "--grad-accum-steps" || "${a}" == --grad-accum-steps=* ]]; then
            has_ga="1"
            break
        fi
    done
    if [[ "${has_ga}" == "0" ]]; then
        TRAIN_CMD+=(--grad-accum-steps 16)
    fi
fi

if [[ "${USE_COMPILE}" == "1" ]]; then
    TRAIN_CMD+=(--compile)
fi
if [[ ${#DEADLINE_ARGS[@]} -gt 0 ]]; then
    TRAIN_CMD+=("${DEADLINE_ARGS[@]}")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    TRAIN_CMD+=("${EXTRA_ARGS[@]}")
fi

INNER_CMD="$(printf '%q ' "${TRAIN_CMD[@]}")"
INNER_SCRIPT="set -euo pipefail; ulimit -c 0 || true; export HSA_ENABLE_COREDUMP=0; mkdir -p /srv/ai/core0_m3_checkpoints/.inductor_cache; cd /workspace; exec ${INNER_CMD}"

DOCKER_CMD=(
    docker run -d
    --name "${CONTAINER_NAME}"
    --entrypoint bash
    --user "$(id -u):$(id -g)"
    --ulimit core=0:0
    --security-opt no-new-privileges:true
    --shm-size 16g
    "${GROUP_FLAGS[@]}"
    "${DEVICE_FLAGS[@]}"
    "${ENV_FLAGS[@]}"
    -v "${WORKSPACE_DIR}:/workspace:ro"
    -v "${SHARD_DIR}:/srv/ai/core0_m3_shards:ro"
    -v "${CKPT_DIR}:/srv/ai/core0_m3_checkpoints"
    "${IMAGE}"
    -lc "${INNER_SCRIPT}"
)

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[m3_driver] DRY RUN — command that would be executed:"
    printf '%q ' "${DOCKER_CMD[@]}"
    echo
    exit 0
fi

# AGENTS.md pre-launch disk guard (< 85%)
check_disk_headroom /
check_disk_headroom /tmp
check_disk_headroom /srv/ai

mkdir -p "${CKPT_DIR}"

if docker ps -a --format '{{.Names}}' | grep -Fxq -- "${CONTAINER_NAME}"; then
    if docker ps --format '{{.Names}}' | grep -Fxq -- "${CONTAINER_NAME}"; then
        echo "[m3_driver] ERROR: Container ${CONTAINER_NAME} is already running! Stop it first." >&2
        exit 1
    fi
    docker rm "${CONTAINER_NAME}" >/dev/null
fi

echo "[m3_driver] Launching detached container ${CONTAINER_NAME} (${GPUS}x R9700)..."
CID="$("${DOCKER_CMD[@]}")"
echo "[m3_driver] Started container ${CONTAINER_NAME} (${CID:0:12})."
echo "[m3_driver] Monitor: docker logs -f ${CONTAINER_NAME}"
echo "[m3_driver] Graceful stop: $0 stop --container-name ${CONTAINER_NAME}"
