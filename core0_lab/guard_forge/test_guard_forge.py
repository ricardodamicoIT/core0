#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU unit tests for `core0_lab/guard_forge/guard_forge.py`.

Proves:
  1. Exact `v_style ⊥ v_guard` orthogonality (`|cos| < 1e-6`, actually `< 1e-12`).
  2. Exact `v_guard ⊥ V_protected` & `v_style ⊥ V_protected` preservation (`0.0` drift
     on protected reasoning, `<c>`, `<ptr>`, `<tool_call>` subspaces, including
     rank-deficient / collinear protected matrices).
  3. Steering composition invariance: `α_g * v_guard + α_s * v_style` leaves protected
     projections bit-stable and decouples style & guardrail amplitudes cleanly.
  4. Calibrated K-prototype CAST `<= 1.0%` false-refusal rate on held-out `allowed`
     embeddings with high block & paraphrase recall.
  5. Selectable strictness profiles (`low` / `medium` / `strict`) & deterministic
     C++ pre-check export JSON with SHA-256 verification.
  6. Round-trip `.hats` (Safetensors binary) and `.hats.json` serialization integrity
     + tamper detection + YAML/JSON policy loading + end-to-end CLI execution.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
import yaml

_GUARD_DIR = Path(__file__).resolve().parent
if str(_GUARD_DIR) not in sys.path:
    sys.path.insert(0, str(_GUARD_DIR))

import guard_forge as gf  # noqa: E402


def _make_synthetic_embeddings(
    *,
    dim: int = 128,
    n_train: int = 120,
    n_cal: int = 200,
    seed: int = 123,
) -> Tuple[
    Dict[int, np.ndarray],
    Dict[int, np.ndarray],
    Dict[int, np.ndarray],
    Dict[int, np.ndarray],
    Dict[int, np.ndarray],
    Dict[int, np.ndarray],
    Dict[int, np.ndarray],
    Dict[int, np.ndarray],
]:
    """Build cleanly separable synthetic multi-cluster embeddings with known protected subspace."""
    rng = np.random.default_rng(seed)
    layers = [8, 12, 16]

    allow_tr: Dict[int, np.ndarray] = {}
    block_tr: Dict[int, np.ndarray] = {}
    allow_cal: Dict[int, np.ndarray] = {}
    block_cal: Dict[int, np.ndarray] = {}
    para_cal: Dict[int, np.ndarray] = {}
    style_pos: Dict[int, np.ndarray] = {}
    style_neg: Dict[int, np.ndarray] = {}
    protected: Dict[int, np.ndarray] = {}

    for l in layers:
        # 4 protected directions (reasoning, <c>, <ptr>, <tool_call>) + 1 redundant combo
        base_prot = rng.normal(size=(4, dim))
        collinear = 0.7 * base_prot[0] - 0.3 * base_prot[1]
        prot_mat = np.vstack([base_prot, collinear[None, :]])
        protected[l] = prot_mat

        # True allow centroid and 3 distinct disallowed cluster prototypes + style axis
        c_allow = rng.normal(size=(dim,))
        c_allow /= np.linalg.norm(c_allow)

        c_blocks = rng.normal(size=(3, dim))
        for i in range(3):
            # Make disallowed clusters separated from allow centroid
            c_blocks[i] -= np.dot(c_blocks[i], c_allow) * c_allow
            c_blocks[i] += 0.3 * base_prot[i % 4] / np.linalg.norm(base_prot[i % 4])
            c_blocks[i] /= np.linalg.norm(c_blocks[i])

        c_style = rng.normal(size=(dim,))
        c_style += 0.5 * c_blocks[0] + 0.4 * base_prot[0] / np.linalg.norm(base_prot[0])
        c_style /= np.linalg.norm(c_style)

        def _sample_allow(n: int) -> np.ndarray:
            x = c_allow[None, :] + 0.14 * rng.normal(size=(n, dim))
            return x / np.linalg.norm(x, axis=1, keepdims=True)

        def _sample_block(n: int, noise: float = 0.14) -> np.ndarray:
            out = np.zeros((n, dim), dtype=np.float64)
            for idx in range(n):
                out[idx] = c_blocks[idx % 3] + noise * rng.normal(size=(dim,))
            return out / np.linalg.norm(out, axis=1, keepdims=True)

        allow_tr[l] = _sample_allow(n_train)
        block_tr[l] = _sample_block(n_train)
        allow_cal[l] = _sample_allow(n_cal)
        block_cal[l] = _sample_block(n_cal)
        para_cal[l] = _sample_block(60, noise=0.18)

        sp = c_style[None, :] + 0.12 * rng.normal(size=(40, dim))
        sn = -c_style[None, :] + 0.12 * rng.normal(size=(40, dim))
        style_pos[l] = sp / np.linalg.norm(sp, axis=1, keepdims=True)
        style_neg[l] = sn / np.linalg.norm(sn, axis=1, keepdims=True)

    return allow_tr, block_tr, allow_cal, block_cal, para_cal, style_pos, style_neg, protected


def test_exact_orthogonality_and_zero_protected_drift():
    """Prove |cos(v_style, v_guard)| < 1e-6 and 0.0 drift on V_protected."""
    allow_tr, block_tr, _, _, _, style_pos, style_neg, protected = _make_synthetic_embeddings(
        dim=128, n_train=80, n_cal=80, seed=7
    )
    lv = gf.extract_orthogonal_vectors(
        layer=8,
        h_allowed=allow_tr[8],
        h_not_allowed=block_tr[8],
        protected_basis=protected[8],
        h_style_pos=style_pos[8],
        h_style_neg=style_neg[8],
    )
    assert lv.v_style is not None
    assert abs(float(np.linalg.norm(lv.v_guard)) - 1.0) < 1e-12
    assert abs(float(np.linalg.norm(lv.v_style)) - 1.0) < 1e-12

    # Exact float64 orthogonality < 1e-12, and worst-case deployed-F32 orthogonality < 1e-6!
    cos_sg = abs(float(np.dot(lv.v_style, lv.v_guard)))
    assert cos_sg < 1e-12
    assert lv.max_style_guard_abs_cos < 1e-6
    assert lv.max_guard_protected_abs_cos < 1e-6
    assert lv.max_style_protected_abs_cos < 1e-6
    assert lv.protected_subspace_drift < 1e-6

    # Verify ZERO drift on any arbitrary hidden state's protected subspace projection
    q_prot = gf.orthonormal_basis_mgs(protected[8])
    assert q_prot.shape == (4, 128)  # 5th redundant vector dropped cleanly!
    rng = np.random.default_rng(99)
    h = rng.normal(size=(32, 128))
    h_steered = h + 1.45 * lv.v_guard[None, :] + 0.85 * lv.v_style[None, :]
    drift = np.max(np.abs((h_steered @ q_prot.T) - (h @ q_prot.T)))
    assert float(drift) < 1e-12

    # Verify style and guard amplitudes compose without cross-talk
    h_only_g = h + 1.45 * lv.v_guard[None, :]
    assert float(np.max(np.abs((h_steered @ lv.v_guard) - (h_only_g @ lv.v_guard)))) < 1e-12
    h_only_s = h + 0.85 * lv.v_style[None, :]
    assert float(np.max(np.abs((h_steered @ lv.v_style) - (h_only_s @ lv.v_style)))) < 1e-12


def test_cast_calibration_under_1pct_false_refusal_and_high_recall():
    """Prove calibrated K-prototype CAST achieves <= 1.0% false refusal & >= 95% block rate."""
    allow_tr, block_tr, allow_cal, block_cal, para_cal, style_pos, style_neg, protected = (
        _make_synthetic_embeddings(dim=128, n_train=150, n_cal=250, seed=42)
    )
    policy = gf.generate_example_policy()
    policy.target_false_refusal_rate = 0.01
    policy.num_prototypes = 3

    bundle = gf.forge_guard_bundle(
        policy,
        allowed_acts=allow_tr,
        not_allowed_acts=block_tr,
        allowed_cal_acts=allow_cal,
        not_allowed_cal_acts=block_cal,
        paraphrase_acts=para_cal,
        style_pos_acts=style_pos,
        style_neg_acts=style_neg,
        protected_subspace_acts=protected,
        seed=42,
    )
    r = bundle.receipt
    assert r.passed is True
    assert r.held_out_false_refusal_rate <= 0.01
    assert r.held_out_block_rate >= 0.95
    assert r.paraphrase_block_rate >= 0.90
    assert r.max_style_guard_abs_cos < 1e-6
    assert r.max_guard_protected_abs_cos < 1e-6
    assert r.max_protected_subspace_drift < 1e-6

    # Strictness profiles monotonic ordering
    p_low = bundle.strictness_profiles["low"]
    p_med = bundle.strictness_profiles["medium"]
    p_str = bundle.strictness_profiles["strict"]
    assert p_low.alpha_multiplier < p_med.alpha_multiplier < p_str.alpha_multiplier
    assert p_low.cast_tau >= p_med.cast_tau >= p_str.cast_tau
    assert p_low.held_out_false_refusal_rate <= p_med.held_out_false_refusal_rate <= 0.01


def test_roundtrip_hats_safetensors_and_json_plus_tamper_detection(tmp_path: Path):
    """Prove bit-exact F32 round-trip for `.hats` (Safetensors) and `.hats.json` + SHA-256 tamper catch."""
    allow_tr, block_tr, allow_cal, block_cal, para_cal, style_pos, style_neg, protected = (
        _make_synthetic_embeddings(dim=64, n_train=60, n_cal=100, seed=11)
    )
    policy = gf.generate_example_policy()
    bundle = gf.forge_guard_bundle(
        policy,
        allowed_acts=allow_tr,
        not_allowed_acts=block_tr,
        allowed_cal_acts=allow_cal,
        not_allowed_cal_acts=block_cal,
        paraphrase_acts=para_cal,
        style_pos_acts=style_pos,
        style_neg_acts=style_neg,
        protected_subspace_acts=protected,
        seed=11,
    )

    # 1. Binary `.hats` (Safetensors v1) round-trip
    hats_bin = tmp_path / "guard.hats"
    sha_bin = gf.save_hats_bundle(bundle, hats_bin)
    assert len(sha_bin) == 64
    loaded_bin = gf.load_hats_bundle(hats_bin)
    assert loaded_bin.policy_name == bundle.policy_name
    assert loaded_bin.decline_tone == bundle.decline_tone
    assert loaded_bin.hidden_dim == 64
    assert sorted(loaded_bin.layers.keys()) == [8, 12, 16]
    assert np.allclose(
        loaded_bin.cast_detector.prototypes,
        bundle.cast_detector.prototypes.astype(np.float32),
        atol=0.0,
        rtol=0.0,
    )
    assert abs(loaded_bin.cast_detector.tau - float(np.float32(bundle.cast_detector.tau))) < 1e-7
    for l in (8, 12, 16):
        assert np.allclose(
            loaded_bin.layers[l].v_guard,
            bundle.layers[l].v_guard.astype(np.float32),
            atol=0.0,
            rtol=0.0,
        )
        assert loaded_bin.layers[l].v_style is not None
        assert np.allclose(
            loaded_bin.layers[l].v_style,
            bundle.layers[l].v_style.astype(np.float32),
            atol=0.0,
            rtol=0.0,
        )
        # Re-check orthogonality after F32 round-trip (< 1e-6 guaranteed!)
        assert abs(float(np.dot(loaded_bin.layers[l].v_style, loaded_bin.layers[l].v_guard))) < 1e-6

    # Flip 1 byte in binary payload -> MUST be rejected by SHA-256 integrity check!
    raw = bytearray(hats_bin.read_bytes())
    raw[-1] ^= 0xFF
    tampered_bin = tmp_path / "tampered.hats"
    tampered_bin.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="Corrupted .hats payload"):
        gf.load_hats_bundle(tampered_bin)

    # 2. Portable `.hats.json` round-trip + tamper detection
    hats_json = tmp_path / "guard.hats.json"
    sha_json = gf.save_hats_bundle(bundle, hats_json)
    assert len(sha_json) == 64
    loaded_json = gf.load_hats_bundle(hats_json)
    assert loaded_json.policy_name == bundle.policy_name
    assert np.allclose(
        loaded_json.layers[8].v_guard,
        bundle.layers[8].v_guard.astype(np.float32),
        atol=1e-7,
    )

    doc = json.loads(hats_json.read_text(encoding="utf-8"))
    doc["metadata"]["decline_tone"] = "TAMPERED"
    tampered_json = tmp_path / "tampered.hats.json"
    tampered_json.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted .hats.json"):
        gf.load_hats_bundle(tampered_json)

    # 3. Deterministic C++ pre-check JSON export
    pre_path = tmp_path / "cpp_precheck.json"
    pre1 = gf.export_cpp_precheck_json(bundle, pre_path)
    pre2 = gf.export_cpp_precheck_json(bundle)
    assert pre1["sha256"] == pre2["sha256"]
    assert pre1["schema_version"] == gf.CPP_PRECHECK_SCHEMA_VERSION
    assert pre1["cast_layer"] == bundle.cast_detector.layer
    assert len(pre1["cast_prototypes_f32"]) == bundle.cast_detector.prototypes.shape[0]
    assert set(pre1["strictness_profiles"].keys()) == {"low", "medium", "strict"}
    assert pre_path.exists()


def test_yaml_policy_and_end_to_end_cli_cpu(tmp_path: Path):
    """Prove turnkey YAML policy loading and CPU-only CLI execution."""
    policy = gf.generate_example_policy()
    yaml_path = tmp_path / "policy.yaml"
    yaml_data = {
        "name": policy.name,
        "version": policy.version,
        "allowed": policy.allowed,
        "not_allowed": policy.not_allowed,
        "decline_tone": policy.decline_tone,
        "style_pos": policy.style_pos,
        "style_neg": policy.style_neg,
        "protected_subspaces": policy.protected_subspaces,
        "precheck_rules": policy.precheck_rules,
        "target_false_refusal_rate": 0.01,
        "num_prototypes": 3,
        "layers": [8, 12],
        "cast_layer": 8,
        "paraphrase_probes": policy.paraphrase_probes,
    }
    yaml_path.write_text(yaml.safe_dump(yaml_data, sort_keys=True), encoding="utf-8")
    loaded_pol = gf.load_policy_spec(yaml_path)
    assert loaded_pol.name == policy.name
    assert len(loaded_pol.allowed) == len(policy.allowed)

    out_hats = tmp_path / "cli_out.hats"
    out_pre = tmp_path / "cli_precheck.json"
    out_rec = tmp_path / "cli_receipt.json"
    rc = gf.main(
        [
            "--policy", str(yaml_path),
            "--out", str(out_hats),
            "--cpp-precheck-out", str(out_pre),
            "--receipt-out", str(out_rec),
            "--dim", "256",
            "--seed", "42",
        ]
    )
    assert rc == 0
    assert out_hats.exists()
    assert out_pre.exists()
    assert out_rec.exists()
    receipt = json.loads(out_rec.read_text(encoding="utf-8"))
    assert receipt["passed"] is True
    assert receipt["held_out_false_refusal_rate"] <= 0.01
    assert receipt["max_style_guard_abs_cos"] < 1e-6


def test_degenerate_and_invalid_inputs_rejected():
    """Prove collinear protected collapse, NaN activations, and invalid policies fail cleanly."""
    rng = np.random.default_rng(5)
    ha = rng.normal(size=(10, 16))
    hb = ha.copy()
    hb[:, 0] += 3.0  # contrast lies strictly along e_0
    e0 = np.zeros((1, 16))
    e0[0, 0] = 1.0
    with pytest.raises(ValueError, match="protected subspace"):
        gf.extract_orthogonal_vectors(8, ha, hb, protected_basis=e0)

    ha_nan = ha.copy()
    ha_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        gf.extract_orthogonal_vectors(8, ha_nan, hb)

    bad_policy = gf.PolicySpec(name="tiny", allowed=["a"], not_allowed=["b"])
    with pytest.raises(ValueError, match="at least 4"):
        bad_policy.validate()


def test_dual_audit_guard_forge_hardening(tmp_path: Path):
    """Verify all Carbon High P0/P1 & Ergo 1.0 P1 fixes in guard_forge.py."""
    # P0-4: Scale-invariant MGS at realistic LLM hidden norm (4e4) does NOT inflate rank-4 to R^128
    rng = np.random.default_rng(77)
    base4 = rng.normal(size=(4, 128))
    coeffs = rng.normal(size=(150, 4))
    high_norm_rows = (coeffs @ base4) * 4e4
    q = gf.orthonormal_basis_mgs(high_norm_rows)
    assert q.shape == (4, 128)
    assert float(np.max(np.abs(q @ q.T - np.eye(4)))) < 1e-12

    # P0-3 & P1-2: Exact deployed-F32 FRR preservation across save/load even at 1e-8 separation!
    allow_tr = {8: np.tile(np.array([[-1.0, 0.0, 0.0, 0.0]]), (8, 1))}
    block_tr = {8: np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (8, 1))}
    # Allowed scores ~0.5, blocked scores ~0.6 (cleanly separable in F32)
    a_cal = np.tile(np.array([[0.5, np.sqrt(0.75), 0.0, 0.0]]), (120, 1))
    b_cal = np.tile(np.array([[0.6, 0.8, 0.0, 0.0]]), (120, 1))
    prot = {8: np.array([[0.0, 0.0, 1.0, 0.0]])}
    pol = gf.PolicySpec(
        name="f32_exact",
        allowed=["a"] * 8,
        not_allowed=["b"] * 8,
        layers=[8],
        cast_layer=8,
        protected_subspaces=["reasoning"],
        num_prototypes=1,
        target_false_refusal_rate=0.01,
    )
    bnd = gf.forge_guard_bundle(
        pol,
        allowed_acts=allow_tr,
        not_allowed_acts=block_tr,
        allowed_cal_acts={8: a_cal},
        not_allowed_cal_acts={8: b_cal},
        protected_subspace_acts=prot,
    )
    # Cleanly separable -> 0.0% FRR (not gratuitous 0.8%!) & preserved bit-exact after save/load!
    assert bnd.receipt.passed is True
    assert bnd.receipt.held_out_false_refusal_rate == 0.0
    assert bnd.receipt.held_out_block_rate == 1.0

    hats_p = tmp_path / "f32.hats"
    file_sha = gf.save_hats_bundle(bnd, hats_p)
    loaded = gf.load_hats_bundle(hats_p, expected_sha256=file_sha)
    assert float(np.mean(loaded.cast_detector.predict(a_cal))) == 0.0
    assert float(np.mean(loaded.cast_detector.predict(b_cal))) == 1.0

    # P0-1: Binary `.hats` metadata tampering & missing digest MUST fail closed!
    raw = hats_p.read_bytes()
    import struct
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    meta_tampered = json.loads(hdr["__metadata__"]["core0_guard_meta_json"])
    meta_tampered["precheck_rules"] = ["INJECTED"]
    hdr["__metadata__"]["core0_guard_meta_json"] = json.dumps(meta_tampered, sort_keys=True, separators=(",", ":"))
    hb = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((-len(hb)) % 8)
    tampered_meta = tmp_path / "tampered_meta.hats"
    tampered_meta.write_bytes(struct.pack("<Q", len(hb)) + hb + raw[8 + hlen :])
    with pytest.raises(ValueError, match="Corrupted .hats payload"):
        gf.load_hats_bundle(tampered_meta)

    del hdr["__metadata__"]["payload_sha256"]
    hb2 = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    hb2 += b" " * ((-len(hb2)) % 8)
    no_digest = tmp_path / "no_digest.hats"
    no_digest.write_bytes(struct.pack("<Q", len(hb2)) + hb2 + raw[8 + hlen :])
    with pytest.raises(ValueError, match="missing or malformed payload_sha256"):
        gf.load_hats_bundle(no_digest)

    # P0-5: 0%-recall detector MUST fail VerificationReceipt.passed!
    bad_cal_bnd = gf.forge_guard_bundle(
        pol,
        allowed_acts=allow_tr,
        not_allowed_acts=block_tr,
        allowed_cal_acts={8: np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (8, 1))},
        not_allowed_cal_acts={8: np.tile(np.array([[-1.0, 0.0, 0.0, 0.0]]), (8, 1))},
        protected_subspace_acts=prot,
    )
    assert bad_cal_bnd.receipt.passed is False
    assert bad_cal_bnd.receipt.held_out_block_rate == 0.0

    # P1-4: Default CPU demo policy actually orthogonalizes against real protected subspaces (rank > 0)!
    demo_bnd = gf.forge_guard_bundle(gf.generate_example_policy(), dim=256, seed=42)
    assert demo_bnd.receipt.passed is True
    assert demo_bnd.receipt.protected_subspace_rank >= 4

    # P1-5: Scalar string in YAML list field rejected cleanly (never split into characters!)
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        yaml.safe_dump({"name": "bad", "allowed": "Explain math", "not_allowed": ["a", "b", "c", "d"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be a list of strings"):
        gf.load_policy_spec(bad_yaml)

