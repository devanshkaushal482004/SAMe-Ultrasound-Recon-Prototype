"""Unit & integration tests verifying SAMe equations (1)-(29), invariants, and Path B CSG."""

from __future__ import annotations

import numpy as np
import pytest

from same_proto.ari.cohort import generate_synthetic_cohort
from same_proto.ari.features import extract_skeleton_features_10d, select_nearest_trunk_joints
from same_proto.ari.geometry import (
    build_acs_from_joints,
    decompose_organ_instance,
    iqr_inlier_mask,
    kabsch_align,
    mean_rotation_so3,
    reconstruct_organ_local,
)
from same_proto.ari.prior import fit_organ_prior, instantiate_organ
from same_proto.ati.contact import compute_control_state
from same_proto.csg.grounder import infer_task_type
from same_proto.update.bayesian import OnlineBayesianUpdater, ProbeObservation, simulate_us_observation


def test_acs_roundtrip_orthonormal():
    jw = {
        "pelvis_root": np.array([3.0, -2.0, 5.0]),
        "left_hip": np.array([14.0, -3.5, 4.0]),
        "right_hip": np.array([-8.0, -3.5, 6.0]),
        "spine_3": np.array([3.0, 38.0, 3.0]),
        "neck": np.array([3.0, 52.0, 5.0]),
    }
    acs = build_acs_from_joints(jw)
    assert np.allclose(acs.rotation @ acs.rotation.T, np.eye(3), atol=1e-7)
    assert np.isclose(np.linalg.det(acs.rotation), 1.0, atol=1e-7)
    pts = np.random.default_rng(0).normal(size=(25, 3)) * 10.0
    assert np.allclose(acs.local_to_world(acs.world_to_local(pts)), pts, atol=1e-7)


def test_kabsch_and_decomposition_exact():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(80, 3)) * np.array([5.0, 3.0, 2.0])
    c_src = src.mean(axis=0)
    # Known rotation + translation + anisotropic scale around template centroid (Eq. 22)
    ang = 0.35
    R_true = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    t_true = np.array([2.5, -1.5, 4.0])
    scale_true = np.array([1.2, 0.85, 1.1])
    dst = ((src - c_src) * scale_true) @ R_true.T + c_src + t_true

    dc, R, ls, _ = decompose_organ_instance(dst, src)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-7)
    assert np.allclose(dc, t_true, atol=1e-6)
    assert np.allclose(np.exp(ls), scale_true, atol=0.05)

    rec = reconstruct_organ_local(src, src.mean(axis=0), dc, ls, R)
    assert np.allclose(rec.mean(axis=0), dst.mean(axis=0), atol=1e-6)


def test_so3_mean_and_iqr():
    R1 = np.eye(3)
    ang = 0.2
    R2 = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    Rm = mean_rotation_so3([R1, R2])
    assert np.isclose(np.linalg.det(Rm), 1.0, atol=1e-7)
    assert np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-7)

    vals = np.array([1.0, 1.1, 1.0, 0.9, 1.05, 10.0])
    mask = iqr_inlier_mask(vals, 1.5)
    assert bool(mask[-1]) is False
    assert int(mask.sum()) == 5


def test_10d_feature_vector_shape():
    cohort = generate_synthetic_cohort(n_subjects=2, seed=3)
    s = cohort[0]
    j_local = {k: s["acs"].world_to_local(v) for k, v in s["joints_world"].items()}
    names = select_nearest_trunk_joints(np.array([-7.5, 21.0, 2.0]), j_local, n_joints=3)
    assert len(names) == 3
    f = extract_skeleton_features_10d(j_local, names)
    assert f.shape == (10,)
    assert -1.0 <= f[-1] <= 1.0


def test_ari_beats_template_mean_on_synthetic():
    cohort = generate_synthetic_cohort(n_subjects=55, seed=10, include_random_pose=True)
    train, test = cohort[:30], cohort[30:]
    prior = fit_organ_prior("liver", train, ref_subject_idx=0, ridge_alpha=1e-2)
    err_mean, err_same = [], []
    for s in test:
        gt_l = s["acs"].world_to_local(s["organs_world"]["liver"][0]).mean(axis=0)
        p_m = instantiate_organ(prior, s["acs"], s["joints_world"], mode="template_mean")
        p_s = instantiate_organ(prior, s["acs"], s["joints_world"], mode="same_linear")
        err_mean.append(np.linalg.norm(p_m.vertices_local.mean(axis=0) - gt_l))
        err_same.append(np.linalg.norm(p_s.vertices_local.mean(axis=0) - gt_l))
    assert float(np.mean(err_same)) < float(np.mean(err_mean))


def test_ati_candidates_valid_pose_and_clearance():
    cohort = generate_synthetic_cohort(n_subjects=25, seed=5, include_random_pose=True)
    prior = fit_organ_prior("liver", cohort[:20], ref_subject_idx=0)
    s = cohort[20]
    inst = instantiate_organ(prior, s["acs"], s["joints_world"])
    zeta = compute_control_state(
        inst,
        ["porta hepatis", "centroid"],
        s["skin_world"][0],
        s["skin_world"][1],
        s["skeleton_points_world"],
        k_cand=3,
    )
    assert 1 <= len(zeta.candidates) <= 3
    for c in zeta.candidates:
        assert 0.0 < c.s_align <= 1.0001
        assert 0.0 <= c.s_skel <= 1.0001
        R = c.probe_pose_4x4[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)


def test_online_bayesian_updater_reduces_error_and_gates_shadow():
    cohort = generate_synthetic_cohort(n_subjects=25, seed=8)
    prior = fit_organ_prior("liver", cohort[:20], ref_subject_idx=0)
    s = cohort[20]
    gt_l = s["acs"].world_to_local(s["organs_world"]["liver"][0])
    gt_dc, _, gt_ls, _ = decompose_organ_instance(gt_l, prior.template_vertices_local)

    inst = instantiate_organ(prior, s["acs"], s["joints_world"])
    zeta = compute_control_state(inst, ["centroid"], s["skin_world"][0], s["skin_world"][1], s["skeleton_points_world"])
    # Inject +3.0 cm superior bias
    zeta.delta_c_cm = zeta.delta_c_cm + np.array([0.0, 3.0, 0.0])
    updater = OnlineBayesianUpdater(prior, zeta, s["acs"])
    err0 = float(np.linalg.norm(updater.mu[:3] - gt_dc))

    # Shadow dropout must NOT move posterior mean
    mu_before = updater.mu.copy()
    _, info_drop = updater.step(ProbeObservation(obs_type="shadow_dropout"))
    assert info_drop["accepted"] is False
    assert np.allclose(updater.mu, mu_before)

    # Valid noisy probe hits should pull posterior closer to ground truth
    rng = np.random.default_rng(99)
    for t in range(1, 6):
        obs = simulate_us_observation(gt_dc, gt_ls, rng, step_idx=t, dropout_prob=0.0, breathing_amp_cm=0.2, pos_noise_cm=0.5)
        updater.step(obs)
    err_final = float(np.linalg.norm(updater.mu[:3] - gt_dc))
    assert err_final < err0


def test_infer_task_type():
    tau, _ = infer_task_type("Evaluate right upper quadrant for free fluid and ascites")
    assert tau == "fluid_detection"
    tau2, _ = infer_task_type("Measure thyroid nodule diameter")
    assert tau2 == "biometry_assessment"


def test_3stage_llm_distill_leak_free_and_ontology_constrained():
    from pathlib import Path
    from same_proto.csg.llm_distill import distill_single_case_3stage
    from same_proto.csg.ontology import AnatomyOntology

    ont = AnatomyOntology.load(Path("data/processed/csg/ontology.json"))
    calls = []

    class MockLLM:
        model_name = "mock-llm"

        def complete_json(self, system_prompt: str, user_prompt: str):
            calls.append((system_prompt, user_prompt))
            if len(calls) == 1:
                return {"symptoms": ["right upper quadrant pain", "jaundice"], "symptom_summary": "right upper quadrant pain; jaundice"}
            if len(calls) == 2:
                return {"organ": "liver", "diagnosis_anchor": "acute cholecystitis", "confidence": 0.95}
            # Deliberately include ONE hallucinated term to prove strict ontology rejection!
            return {"locations": ["gallbladder fossa", "hallucinated_fake_lobe", "common bile duct"], "evidence_quote": "US showed wall thickening."}

    unit, audit = distill_single_case_3stage(
        client=MockLLM(),
        ontology=ont,
        case_prompt="A 45-year-old woman presented with right upper quadrant pain and jaundice.",
        final_diagnosis="Acute cholecystitis",
        diagnostic_reasoning="Abdominal ultrasound revealed gallbladder wall thickening and biliary dilation.",
        pmcid="PMC9999999",
    )
    assert len(calls) == 3
    # Stage 1 MUST NOT receive diagnosis or reasoning!
    assert "cholecystitis" not in calls[0][1].lower()
    assert "ultrasound" not in calls[0][1].lower()
    assert unit is not None
    assert unit.o_organ == "liver"
    assert unit.organ_uberon_id == "UBERON:0002107"
    assert "hallucinated_fake_lobe" not in unit.a_locations
    assert "hallucinated_fake_lobe" in audit["rejected_locations"]
    assert "gallbladder fossa" in unit.a_locations
    assert "common bile duct" in unit.a_locations
