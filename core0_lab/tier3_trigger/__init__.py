# Copyright 2026 Core 0 Open Contributors
# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C1 — Gate E2: Tier-3 UTF-8 Aho-Corasick Trigger & C++ Security Gate.

Keeps `aho_corasick_utf8` importable without requiring the optional `tokenizers`
package, while exposing all `delimiter_sanitizer` symbols cleanly when available.
"""

from .aho_corasick_utf8 import (
    GlobalIdf64K,
    RepoIdfIndex,
    Tier3TriggerEngine,
    TriggerCandidate,
    TriggerConfig,
    TriggerMatch,
    TriggerPattern,
    Utf8AhoCorasick,
    load_omni_kb_catalog,
)

__all__ = [
    "GlobalIdf64K",
    "RepoIdfIndex",
    "Tier3TriggerEngine",
    "TriggerCandidate",
    "TriggerConfig",
    "TriggerMatch",
    "TriggerPattern",
    "Utf8AhoCorasick",
    "load_omni_kb_catalog",
]

try:
    from .delimiter_sanitizer import (
        CONTROL_TOKEN_MAX_ID,
        CONTROL_TOKEN_MIN_ID,
        CORE0_CONTROL_TOKENS,
        DEFAULT_HARNESS_TOOLS,
        DEFAULT_OMNI_TOOLS,
        SanitizedCard,
        SecurityAuditResult,
        SecurityViolationError,
        Tier2OverrideSignal,
        TurnInjectionResult,
        audit_rendered_turn_for_hijack,
        emit_tier2_override_mask,
        render_turn_with_kb_refs,
        sanitize_kb_ref_document,
    )

    __all__ += [
        "CONTROL_TOKEN_MAX_ID",
        "CONTROL_TOKEN_MIN_ID",
        "CORE0_CONTROL_TOKENS",
        "DEFAULT_HARNESS_TOOLS",
        "DEFAULT_OMNI_TOOLS",
        "SanitizedCard",
        "SecurityAuditResult",
        "SecurityViolationError",
        "Tier2OverrideSignal",
        "TurnInjectionResult",
        "audit_rendered_turn_for_hijack",
        "emit_tier2_override_mask",
        "render_turn_with_kb_refs",
        "sanitize_kb_ref_document",
    ]
except ImportError:
    pass
