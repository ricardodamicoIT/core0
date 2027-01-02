#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside the donor image. The host's torchrun may be a different version.
# Preserve PID 1 and pass every argument through without a second shell parse.
set -euo pipefail

if ! usage="$(torchrun --help)"; then
    echo "[core0_donor] Cannot query the container's torchrun options" >&2
    exit 1
fi

# Match complete option names in argparse usage or option lines. Probe before
# starting workers so a training failure can never trigger a fallback launch.
timeout_args=()
if [[ "$usage" =~ (^|[[:space:]\[,])--shutdown-timeout([][:space:],=]|$) ]]; then
    timeout_args=(--shutdown-timeout 300)
elif [[ "$usage" =~ (^|[[:space:]\[,])--shutdown_timeout([][:space:],=]|$) ]]; then
    timeout_args=(--shutdown_timeout 300)
else
    echo "[core0_donor] Using torchrun's default shutdown grace period" >&2
fi

exec torchrun "${timeout_args[@]}" "$@"
