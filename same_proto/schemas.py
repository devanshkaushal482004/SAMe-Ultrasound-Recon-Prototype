"""Core data contracts matching SAMe (arXiv:2604.25646v2) equations (1)-(3) and (27)-(28)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal
import numpy as np

CORE_ORGANS: tuple[str, ...] = (
    "aorta",
    "bladder",
    "heart",
    "left_kidney",
    "right_kidney",
    "liver",
    "lung",
    "pancreas",
    "spleen",
    "thyroid",
    "ivc",
)

TaskType = Literal[
    "localization",
    "screening",
    "standard_view_acquisition",
    "biometry_assessment",
    "fluid_detection",
]


@dataclass(frozen=True)
class SemanticUnit:
    """5-tuple u = (s, d, o, a, b) from Section 4.3 (p. 17) with open-data provenance.

    Note: task type `tau` is deliberately NOT stored here; it is inferred dynamically at
    query time from the clinical query + retrieved evidence (matching SAMe Eq. 1).
    """

    unit_id: str
    s_symptom: str
    d_diagnosis: str
    o_organ: str
    a_locations: list[str]
    b_evidence: str
    # Open-data provenance (Path B: PMC-Patients + Uberon)
    source_dataset: str = "PMC-Patients"
    patient_uid: str = ""
    pmid: str = ""
    organ_uberon_id: str = ""
    location_uberon_ids: list[str] = field(default_factory=list)
    age: str = ""
    gender: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SemanticUnit":
        return cls(**d)


@dataclass
class CSGOutput:
    """Output (o, tau, r) of f_CSG(c) (Eq. 1)."""

    query: str
    organ: str                       # o: standardized primary target organ
    task_type: TaskType              # tau: inferred dynamically at runtime
    roi_locations: list[str]         # r: prioritized anatomical subregions/ROIs
    secondary_organs: list[str] = field(default_factory=list)
    organ_scores: dict[str, float] = field(default_factory=dict)
    location_scores: dict[str, float] = field(default_factory=dict)
    organ_uberon_id: str = ""
    location_uberon_ids: dict[str, str] = field(default_factory=dict)
    retrieved_units: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "rag"                # "rag" or "baseline_no_rag"
    backend: str = "path_b_pmc_uberon"
    tau_confidence: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ACSFrame:
    """Subject-specific Anatomical Coordinate System (o^ACS, R^ACS) (Eq. 11, 23).

    Convention (row-vector affine, matching SAMe Supplementary):
      local  = (world - origin) @ R.T
      world  = local @ R + origin
    Axes: +x = subject left (lateral), +y = superior (cranial), +z = anterior.
    Units: centimeters (matching MHR convention in SAMe p. 34).
    """

    origin: np.ndarray               # (3,)
    rotation: np.ndarray             # (3, 3) orthonormal, rows are local basis vectors in world frame

    def world_to_local(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        return (pts - self.origin) @ self.rotation.T

    def local_to_world(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        return pts @ self.rotation + self.origin


@dataclass
class OrganPrior:
    """Offline learned prior for one organ class k (Section 4.4.3, Eqs. 19-21)."""

    organ: str
    template_vertices_local: np.ndarray  # (N_v, 3) fixed reference-local template (Eq. 12)
    template_faces: np.ndarray           # (N_f, 3) int32
    template_centroid_local: np.ndarray  # (3,) c_bar_{k,temp}
    ref_joint_names: list[str]           # fixed nearest N=3 trunk-whitelist joints
    w_pos: np.ndarray                    # (D+1, 3) augmented linear weights [W; b] for Δc
    w_scale: np.ndarray                  # (D+1, 3) augmented linear weights [W; b] for ℓ
    mean_rotation: np.ndarray            # (3, 3) R_bar_k (SO(3) mean prior)
    var_pos: np.ndarray                  # (3,) σ²_{pos,k} residual variance (Eq. 20)
    var_scale: np.ndarray                # (3,) σ²_{scale,k} residual variance (Eq. 20)
    cov_delta_c: np.ndarray              # (3, 3) Σ_{Δc,k} empirical covariance (Eq. 21)
    n_train_raw: int
    n_train_kept: int
    ridge_alpha: float = 1e-3
    landmarks_local: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class OrganInstance:
    """Instantiated anatomical representation z_a for one organ (Eq. 2, 22-23)."""

    organ: str
    vertices_local: np.ndarray           # (N_v, 3)
    vertices_world: np.ndarray           # (N_v, 3)
    faces: np.ndarray                    # (N_f, 3)
    delta_c_hat: np.ndarray              # (3,)
    log_scale_hat: np.ndarray            # (3,)
    scale_hat: np.ndarray                # (3,) = exp(log_scale_hat)
    mean_rotation: np.ndarray            # (3, 3) R_bar_k
    var_pos: np.ndarray                  # (3,) σ²_{pos,k}
    var_scale: np.ndarray                # (3,) σ²_{scale,k}
    cov_delta_c: np.ndarray              # (3, 3) Σ_{Δc,k}
    centroid_world: np.ndarray           # (3,)
    landmarks_world: dict[str, np.ndarray] = field(default_factory=dict)
    acs: ACSFrame | None = None
    joint_names_used: list[str] = field(default_factory=list)


@dataclass
class ContactCandidate:
    """One ranked skin-contact probe candidate (Eqs. 24-26, 29, 44-51)."""

    rank: int
    contact_point_world: np.ndarray      # (3,) q
    surface_normal_world: np.ndarray     # (3,) outward unit normal n(q)
    target_ray_world: np.ndarray         # (3,) unit vector r(q) from q to p_tar
    s_align: float                       # -n(q)^T r(q)
    d_skel_cm: float                     # min ray-to-bone distance in cm
    s_skel: float                        # min(1, d_skel / δ_skel)
    score: float                         # s_align * s_skel
    probe_pose_4x4: np.ndarray           # (4, 4) contact-aware 6-DoF initialization pose

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "contact_point_cm": [round(float(x), 3) for x in self.contact_point_world],
            "surface_normal": [round(float(x), 4) for x in self.surface_normal_world],
            "target_ray": [round(float(x), 4) for x in self.target_ray_world],
            "s_align": round(float(self.s_align), 4),
            "d_skel_cm": round(float(self.d_skel_cm), 3),
            "s_skel": round(float(self.s_skel), 4),
            "score": round(float(self.score), 4),
            "probe_pose_4x4": [[round(float(v), 4) for v in row] for row in self.probe_pose_4x4],
        }


@dataclass
class ControlState:
    """Explicit control-facing state ζ_k from Eq. (27):

    ζ_k = (V^{pred,world}_{i,k}, Q_top, R_bar_k; Σ_{Δc,k}, σ²_{pos,k}, σ²_{scale,k})
    """

    organ: str
    target_name: str
    target_point_world: np.ndarray       # (3,) p_tar
    vertices_world: np.ndarray           # (N_v, 3)
    faces: np.ndarray                    # (N_f, 3)
    candidates: list[ContactCandidate]   # Q_top (up to K_cand=3)
    mean_rotation: np.ndarray            # (3, 3) R_bar_k
    cov_delta_c: np.ndarray              # (3, 3) Σ_{Δc,k}
    var_pos: np.ndarray                  # (3,) σ²_{pos,k}
    var_scale: np.ndarray                # (3,) σ²_{scale,k}
    seed_proj_world: np.ndarray          # (3,) p_proj from Eq. (24)
    delta_c_cm: np.ndarray               # (3,) current posterior mean displacement
    log_scale: np.ndarray                # (3,) current posterior mean log-scale
    update_step: int = 0                 # 0 = static one-shot SAMe; >0 = after F(ζ_k, y) updates

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "organ": self.organ,
            "target_name": self.target_name,
            "target_point_cm": [round(float(x), 3) for x in self.target_point_world],
            "seed_projection_cm": [round(float(x), 3) for x in self.seed_proj_world],
            "n_vertices": int(self.vertices_world.shape[0]),
            "n_faces": int(self.faces.shape[0]),
            "delta_c_cm": [round(float(x), 3) for x in self.delta_c_cm],
            "scale": [round(float(x), 3) for x in np.exp(self.log_scale)],
            "sigma_pos_cm": [round(float(np.sqrt(max(x, 0.0))), 3) for x in self.var_pos],
            "sigma_scale_log": [round(float(np.sqrt(max(x, 0.0))), 3) for x in self.var_scale],
            "update_step": self.update_step,
            "top_candidates": [c.to_dict() for c in self.candidates],
        }
