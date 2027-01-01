"""Online Bayesian / Kalman posterior updater implementing SAMe Eq. (28): ζ_k^+ = F(ζ_k, y).

Closes SAMe's #1 stated limitation (static one-shot prior) on the exact 6-DoF
state `[Δc_x, Δc_y, Δc_z, ℓ_x, ℓ_y, ℓ_z]` using residual uncertainties `(σ²_pos,k, σ²_scale,k)`
and covariance `Σ_{Δc,k}` already emitted inside `ControlState ζ_k`.

Includes:
  - Robust Mahalanobis gating + acoustic shadow (bowel-gas / rib) rejection
  - Respiratory process-noise inflation along the superior-inferior (+y) axis
  - Virtual ultrasound probe simulator backed by ground-truth subject meshes
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from same_proto.ari.geometry import reconstruct_organ_local
from same_proto.schemas import ACSFrame, ControlState, OrganPrior


@dataclass
class ProbeObservation:
    """Simulated or real-time ultrasound observation `y` derived from a probe touch."""

    obs_type: str                        # "centroid_hit", "partial_extent", "shadow_dropout", "miss"
    measured_delta_c_local: np.ndarray | None = None
    measured_log_scale: np.ndarray | None = None
    obs_cov_pos: np.ndarray | None = None
    obs_cov_scale: np.ndarray | None = None
    note: str = ""


class OnlineBayesianUpdater:
    """Linear-Gaussian (Kalman) posterior filter over `[Δc ∈ R^3, ℓ ∈ R^3]`."""

    def __init__(
        self,
        prior: OrganPrior,
        state: ControlState,
        acs: ACSFrame,
        resp_noise_y_cm: float = 0.35,
        mahalanobis_gate: float = 11.34,  # chi2(df=3, p=0.99)
    ) -> None:
        self.prior = prior
        self.state = state
        self.acs = acs
        self.mahalanobis_gate = mahalanobis_gate

        # State vector θ = [Δc_x, Δc_y, Δc_z, ℓ_x, ℓ_y, ℓ_z]
        self.mu = np.concatenate([state.delta_c_cm, state.log_scale]).astype(np.float64)

        # Initialize 6x6 covariance directly from SAMe's emitted residual variances
        P = np.zeros((6, 6), dtype=np.float64)
        P[:3, :3] = np.diag(np.maximum(state.var_pos, 0.25))
        P[3:, 3:] = np.diag(np.maximum(state.var_scale, 0.005))
        self.P = P

        # Mild respiratory process noise primarily along superior-inferior axis (+y)
        self.Q_resp = np.diag([0.05**2, resp_noise_y_cm**2, 0.08**2, 0.0, 0.0, 0.0])

    def step(self, obs: ProbeObservation) -> tuple[ControlState, dict]:
        """Apply F(ζ_k, y) -> ζ_k^+ and return (updated ControlState, diagnostics)."""
        # Predict step (minor breathing drift uncertainty)
        self.P = self.P + self.Q_resp

        if obs.obs_type in ("shadow_dropout", "miss"):
            # Do NOT corrupt state with invalid bowel-gas/rib shadow; inflate uncertainty slightly
            self.P[:3, :3] *= 1.08
            info = {"accepted": False, "reason": obs.obs_type, "mahalanobis_sq": None}
            return self._sync_state(), info

        accepted_parts = []
        maha_sq = None

        if obs.measured_delta_c_local is not None and obs.obs_cov_pos is not None:
            H = np.zeros((3, 6), dtype=np.float64)
            H[:, :3] = np.eye(3)
            z = np.asarray(obs.measured_delta_c_local, dtype=np.float64)
            R = np.asarray(obs.obs_cov_pos, dtype=np.float64)
            innov = z - H @ self.mu
            S = H @ self.P @ H.T + R
            maha_sq = float(innov.T @ np.linalg.solve(S, innov))
            if maha_sq <= self.mahalanobis_gate:
                K = self.P @ H.T @ np.linalg.inv(S)
                self.mu = self.mu + K @ innov
                I_KH = np.eye(6) - K @ H
                # Joseph-form covariance update for numerical stability
                self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
                accepted_parts.append("pos")

        if obs.measured_log_scale is not None and obs.obs_cov_scale is not None:
            H = np.zeros((3, 6), dtype=np.float64)
            H[:, 3:] = np.eye(3)
            z = np.asarray(obs.measured_log_scale, dtype=np.float64)
            R = np.asarray(obs.obs_cov_scale, dtype=np.float64)
            innov = z - H @ self.mu
            S = H @ self.P @ H.T + R
            K = self.P @ H.T @ np.linalg.inv(S)
            self.mu = self.mu + K @ innov
            self.mu[3:] = np.clip(self.mu[3:], -0.6, 0.6)
            I_KH = np.eye(6) - K @ H
            self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
            accepted_parts.append("scale")

        self.state.update_step += 1
        info = {
            "accepted": len(accepted_parts) > 0,
            "updated_parts": accepted_parts,
            "mahalanobis_sq": round(maha_sq, 3) if maha_sq is not None else None,
            "note": obs.note,
        }
        return self._sync_state(), info

    def _sync_state(self) -> ControlState:
        dc = self.mu[:3].copy()
        ls = self.mu[3:].copy()
        v_local = reconstruct_organ_local(
            self.prior.template_vertices_local,
            self.prior.template_centroid_local,
            dc,
            ls,
            self.prior.mean_rotation,
        )
        v_world = self.acs.local_to_world(v_local)
        self.state.delta_c_cm = dc
        self.state.log_scale = ls
        self.state.vertices_world = v_world
        self.state.target_point_world = v_world.mean(axis=0)
        self.state.var_pos = np.maximum(np.diag(self.P[:3, :3]).copy(), 1e-4)
        self.state.var_scale = np.maximum(np.diag(self.P[3:, 3:]).copy(), 1e-5)
        self.state.cov_delta_c = self.P[:3, :3].copy()
        return self.state


def simulate_us_observation(
    gt_delta_c_local: np.ndarray,
    gt_log_scale: np.ndarray,
    rng: np.random.Generator,
    step_idx: int,
    pos_noise_cm: float = 0.85,
    scale_noise_log: float = 0.08,
    breathing_amp_cm: float = 0.65,
    dropout_prob: float = 0.15,
) -> ProbeObservation:
    """Simulate a realistic noisy B-mode ultrasound observation with breathing & gas shadow."""
    if rng.random() < dropout_prob:
        return ProbeObservation(
            obs_type="shadow_dropout",
            note="Simulated rib/bowel-gas acoustic shadow; measurement gated.",
        )
    resp_shift = np.array([0.0, breathing_amp_cm * np.sin(0.9 * step_idx), 0.0])
    z_dc = gt_delta_c_local + resp_shift + rng.normal(0.0, pos_noise_cm, size=3)
    z_ls = gt_log_scale + rng.normal(0.0, scale_noise_log, size=3)
    R_pos = np.diag([pos_noise_cm**2, (pos_noise_cm + 0.4 * breathing_amp_cm) ** 2, pos_noise_cm**2])
    R_scl = np.eye(3) * (scale_noise_log**2)
    return ProbeObservation(
        obs_type="centroid_hit",
        measured_delta_c_local=z_dc,
        measured_log_scale=z_ls,
        obs_cov_pos=R_pos,
        obs_cov_scale=R_scl,
        note=f"Simulated B-mode touch #{step_idx} (resp_y={resp_shift[1]:+.2f} cm).",
    )
