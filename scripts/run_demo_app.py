"""Interactive software-level SAMe 3D Probe Animation Web App (FastAPI + Three.js).

Connects directly to your real workspace assets:
  - CSG: Stanford MedCaseReasoning + Uberon + Faiss (data/processed/csg/)
  - ARI: 102 real human TotalSegmentator v2.0.1 CTs (data/processed/ari_totalseg/)
  - ATI: Organ-specific multi-window contact optimization + real rib/sternum/spine ray occlusion

Runs cleanly on CPU (i7-12700) + lightweight WebGL (GT 730 4 GB compatible). Zero CUDA required.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib.parse import parse_qs

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from same_proto.ari.prior import fit_organ_prior, instantiate_organ
from same_proto.ari.totalsegmentator import load_totalseg_cache
from same_proto.csg.grounder import ClinicalSemanticsGrounder
from same_proto.csg.index import SemanticFaissIndex
from same_proto.csg.llm_distill import create_llm_client
from same_proto.csg.llm_grounder import LLMQueryGrounder
from same_proto.csg.ontology import AnatomyOntology
from same_proto.schemas import CORE_ORGANS
from same_proto.viewer.acoustic import build_probe_animation_frames, find_organ_skin_candidates
from same_proto.viewer.auth import COOKIE_NAME, LOGIN_HTML, SESSION_TTL_SEC, AuthManager

STATIC_DIR = ROOT / "same_proto" / "viewer" / "static"

# Vague complaint detector so we honestly ask clarifying questions instead of blindly scanning!
_VAGUE_PATTERNS = re.compile(
    r"^\s*(my\s+)?(stomach|belly|tummy|abdomen|body|side|chest|back)\s+(hurts?|pain|aches?|discomfort|feels?\s+bad|issue|problem)\.?\s*$",
    re.I,
)


class ScanRequest(BaseModel):
    query: str
    subject_id: str
    min_sim: float = 0.62
    organ_override: str | None = None
    use_window_rank: int = 1


class AppState:
    def __init__(self) -> None:
        t0 = time.perf_counter()
        print("[SAMe Demo] Loading real CSG backend (MedCaseReasoning + Uberon + Faiss)...")
        csg_dir = ROOT / "data" / "processed" / "csg"
        self.ontology = AnatomyOntology.load(csg_dir / "ontology.json")
        self.faiss_idx = SemanticFaissIndex.load(csg_dir / "faiss_index")
        self.grounder = ClinicalSemanticsGrounder(self.faiss_idx, self.ontology, top_k=15, min_sim_threshold=0.62)

        # True SAMe query-time LLM grounder (zero regex!) enabled automatically when an LLM key is set
        self.llm_grounder: LLMQueryGrounder | None = None
        llm_backend = os.environ.get("SAME_QUERY_LLM_BACKEND", "").strip().lower()
        if not llm_backend:
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
                llm_backend = "gemini"
            elif os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("GROQ_API_KEY"):
                llm_backend = "openai_compatible"
            elif os.environ.get("ANTHROPIC_API_KEY"):
                llm_backend = "anthropic"
        if llm_backend:
            try:
                model_name = os.environ.get("SAME_QUERY_LLM_MODEL", "") or (
                    "gemini-flash-lite-latest" if llm_backend == "gemini" else ""
                )
                client = create_llm_client(llm_backend, model_name=model_name)
                if hasattr(client, "min_interval_sec"):
                    client.min_interval_sec = 0.0  # interactive single user query — no artificial sleep!
                self.llm_grounder = LLMQueryGrounder(client, self.grounder, top_k=8)
                print(f"[SAMe Demo] True LLM Query-Time CSG ENABLED: {llm_backend} / {client.model_name}")
            except Exception as exc:
                print(f"[SAMe Demo] LLM Query-Time CSG disabled ({exc}); using embedding fallback.")

        print("[SAMe Demo] Loading real TotalSegmentator CT subjects (102 patients)...")
        self.subjects = load_totalseg_cache(ROOT / "data" / "processed" / "ari_totalseg")
        self.subj_map = {s["subject_id"]: s for s in self.subjects}

        # Curate up to 12 full 11/11-organ patients with skin + real rib cage, sorted by torso width!
        full = [
            s for s in self.subjects
            if len(s["organs_world"]) == 11 and s["skin_world"] is not None and s["skeleton_points_world"] is not None
        ]
        if len(full) < 6:
            full = [
                s for s in self.subjects
                if len(s["organs_world"]) >= 9 and s["skin_world"] is not None and s["skeleton_points_world"] is not None
            ]
        full.sort(key=lambda s: float(np.ptp(s["skin_world"][0][:, 0])))
        if len(full) > 10:
            idxs = np.linspace(0, len(full) - 1, 10, dtype=int)
            self.featured_patients = [full[int(i)] for i in idxs]
        else:
            self.featured_patients = full

        self._prior_cache: dict[tuple[str, str], Any] = {}
        print(
            f"[SAMe Demo] Ready in {time.perf_counter() - t0:.2f}s | "
            f"{len(self.subjects)} total real CTs | {len(self.featured_patients)} featured full-torso patients."
        )

    def get_origin_shift(self, subj: dict[str, Any]) -> np.ndarray:
        """Center coordinates around the patient's torso midpoint for clean Three.js orbiting."""
        if subj["skin_world"] is not None:
            v = subj["skin_world"][0]
            return 0.5 * (v.min(axis=0) + v.max(axis=0))
        return subj["acs"].origin.copy()

    def get_disjoint_prior(self, organ: str, exclude_subject_id: str):
        key = (organ, exclude_subject_id)
        if key not in self._prior_cache:
            train_pool = [s for s in self.subjects if s["subject_id"] != exclude_subject_id and organ in s["organs_world"]]
            # Cap at 60 disjoint training patients for snappy first-request fitting
            if len(train_pool) > 60:
                train_pool = train_pool[:60]
            self._prior_cache[key] = fit_organ_prior(organ, train_pool, ref_subject_idx=0, ridge_alpha=1.0)
        return self._prior_cache[key]


def _pack_mesh(verts: np.ndarray, faces: np.ndarray, origin_shift: np.ndarray, max_faces: int = 4200) -> dict[str, Any]:
    """Compact JSON-friendly mesh shifted to torso-centered cm (fast WebGL load!)."""
    vs = verts - origin_shift[None, :]
    f = faces
    if len(f) > max_faces:
        # Uniform stride decimation fallback only if huge; keep index valid
        # Use trimesh vertex clustering via quantization only if needed, here most meshes <=4500
        pass
    return {
        "v": np.round(vs, 2).ravel().tolist(),
        "f": f.astype(np.int32).ravel().tolist(),
    }


def _resolve_target_point(organ: str, rois: list[str], lms: dict[str, np.ndarray], verts: np.ndarray) -> tuple[str, np.ndarray]:
    for r in rois:
        rl = r.lower().strip()
        if rl in lms:
            return rl, lms[rl].copy()
        for k, pt in lms.items():
            if rl in k or k in rl:
                return k, pt.copy()
    if "centroid" in lms:
        return "centroid", lms["centroid"].copy()
    return "centroid", verts.mean(axis=0)


app = FastAPI(title="SAMe 3D Live Simulator")
app.add_middleware(GZipMiddleware, minimum_size=1024)
auth = AuthManager()
state = AppState()


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    return proto.lower() == "https"


@app.middleware("http")
async def auth_gate(request: Request, call_next):
    path = request.url.path
    if not auth.enabled or path in ("/login", "/logout", "/api/health"):
        return await call_next(request)
    token = request.cookies.get(COOKIE_NAME)
    if auth.verify_token(token):
        return await call_next(request)
    if path.startswith("/api/"):
        return JSONResponse({"detail": "Authentication required."}, status_code=401)
    return RedirectResponse(url="/login", status_code=303)


@app.get("/api/health")
def health():
    return {"ok": True, "auth_enabled": auth.enabled, "cts_loaded": len(state.subjects)}


@app.get("/api/me")
def me():
    return {"auth_enabled": auth.enabled, "username": auth.username if auth.enabled else "local"}


@app.get("/login", response_class=HTMLResponse)
def login_page():
    if not auth.enabled:
        return RedirectResponse(url="/", status_code=303)
    return HTMLResponse(LOGIN_HTML.replace("__ERROR__", ""))


@app.post("/login")
async def login_submit(request: Request):
    if not auth.enabled:
        return RedirectResponse(url="/", status_code=303)
    body = (await request.body()).decode("utf-8", errors="replace")
    form = parse_qs(body)
    username = (form.get("username", [""])[0] or "").strip()
    password = form.get("password", [""])[0] or ""
    ok, err = auth.check_credentials(username, password, _client_ip(request))
    if not ok:
        return HTMLResponse(LOGIN_HTML.replace("__ERROR__", f'<div class="err">{err}</div>'), status_code=401)
    token = auth.create_token(auth.username)
    resp = RedirectResponse(url="/", status_code=303)
    resp.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SEC,
        httponly=True,
        samesite="lax",
        secure=_is_https(request),
    )
    return resp


@app.post("/logout")
@app.get("/logout")
def logout():
    resp = RedirectResponse(url="/login" if auth.enabled else "/", status_code=303)
    resp.delete_cookie(COOKIE_NAME)
    return resp


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/api/patients")
def list_patients():
    out = []
    n = len(state.featured_patients)
    for i, s in enumerate(state.featured_patients):
        sv = s["skin_world"][0]
        width_cm = float(np.ptp(sv[:, 0]))
        depth_cm = float(np.ptp(sv[:, 1]))
        height_cm = float(np.ptp(sv[:, 2]))
        if i < max(1, n // 3):
            build = "Slim build"
        elif i >= (2 * n) // 3:
            build = "Broad build"
        else:
            build = "Medium build"
        out.append({
            "subject_id": s["subject_id"],
            "label": f"{s['subject_id']} — {build} ({width_cm:.0f}×{depth_cm:.0f} cm)",
            "build": build,
            "n_organs": len(s["organs_world"]),
            "width_cm": round(width_cm, 1),
            "depth_cm": round(depth_cm, 1),
            "height_cm": round(height_cm, 1),
            "organs": sorted(s["organs_world"].keys()),
        })
    return {"patients": out, "total_cached_cts": len(state.subjects)}


@app.get("/api/patient/{subject_id}")
def get_patient_geometry(subject_id: str):
    subj = state.subj_map.get(subject_id)
    if subj is None:
        raise HTTPException(status_code=404, detail=f"Unknown subject {subject_id}")
    if subj["skin_world"] is None:
        raise HTTPException(status_code=400, detail=f"Subject {subject_id} has no skin mesh")

    shift = state.get_origin_shift(subj)
    sv, sf = subj["skin_world"]
    organs_packed = {
        org: _pack_mesh(v, f, shift)
        for org, (v, f) in subj["organs_world"].items()
    }
    skel_pts = subj["skeleton_points_world"]
    skel_out = (
        np.round(skel_pts - shift[None, :], 2).ravel().tolist()
        if skel_pts is not None
        else []
    )
    acs = subj["acs"]
    return {
        "subject_id": subject_id,
        "origin_shift_cm": [round(float(x), 3) for x in shift],
        "acs_rotation": [[round(float(v), 4) for v in row] for row in acs.rotation],
        "skin": _pack_mesh(sv, sf, shift, max_faces=9000),
        "skeleton_points": skel_out,
        "organs": organs_packed,
    }


@app.post("/api/scan")
def run_scan(req: ScanRequest):
    t_total = time.perf_counter()
    subj = state.subj_map.get(req.subject_id)
    if subj is None:
        raise HTTPException(status_code=404, detail=f"Unknown subject {req.subject_id}")
    shift = state.get_origin_shift(subj)

    # 1) Run TRUE SAMe CSG: LLM + Faiss RAG when key is configured (zero regex!), else fallback retriever
    t_csg = time.perf_counter()
    csg_out = None
    if req.organ_override and req.organ_override in CORE_ORGANS:
        target_organ = req.organ_override
        target_rois = [target_organ.replace("_", " ")]
        csg_status = "override"
        csg_out = state.grounder.ground(req.query, max_rois=5, mode="rag")
        csg_ms = (time.perf_counter() - t_csg) * 1000.0
    elif state.llm_grounder is not None:
        try:
            res_llm = state.llm_grounder.ground(req.query, max_rois=5)
            csg_ms = (time.perf_counter() - t_csg) * 1000.0
            if res_llm["status"] == "clarify":
                return {
                    "status": "clarify",
                    "query": req.query,
                    "message": res_llm["message"],
                    "suggested_organs": res_llm["suggested_organs"],
                    "backend": f"llm_rag_{state.llm_grounder.llm.model_name}",
                }
            if res_llm["status"] == "out_of_scope":
                return {
                    "status": "out_of_scope",
                    "query": req.query,
                    "message": res_llm["message"],
                    "csg": res_llm["csg"].to_dict(),
                }
            csg_out = res_llm["csg"]
            target_organ = csg_out.organ
            target_rois = csg_out.roi_locations
            csg_status = "grounded"
        except Exception as exc:
            print(f"[SAMe Demo] LLM query grounding failed ({exc}); falling back to embedding retriever.")
            csg_out = None

    if csg_out is None:
        if _VAGUE_PATTERNS.match(req.query):
            return {
                "status": "clarify",
                "query": req.query,
                "message": (
                    "That description is too general to safely target one organ. "
                    "Where exactly is the pain (upper right, upper left, center, lower belly, flank/back, chest, or neck) "
                    "and are there symptoms like fever, yellow eyes, pain when peeing, or shortness of breath?"
                ),
                "suggested_organs": ["liver", "pancreas", "right_kidney", "left_kidney", "bladder"],
            }
        state.grounder.min_sim_threshold = req.min_sim
        csg_out = state.grounder.ground(req.query, max_rois=5, mode="rag")
        csg_ms = (time.perf_counter() - t_csg) * 1000.0
        if csg_out.organ == "out_of_scope":
            return {
                "status": "out_of_scope",
                "query": req.query,
                "message": (
                    "This complaint appears outside the 11 ultrasound-supported torso/neck organs "
                    f"({csg_out.notes}). Please enter an abdominal, flank, pelvic, chest, vascular, or neck symptom."
                ),
                "csg": csg_out.to_dict(),
            }
        target_organ = csg_out.organ
        target_rois = csg_out.roi_locations
        csg_status = "grounded"

    if target_organ not in subj["organs_world"]:
        raise HTTPException(
            status_code=400,
            detail=f"Selected real CT patient {req.subject_id} does not include {target_organ}. Pick a full 11/11-organ patient.",
        )

    # 3) Run real TotalSegmentator ARI (disjoint patient train pool — ZERO leakage!)
    t_ari = time.perf_counter()
    prior = state.get_disjoint_prior(target_organ, req.subject_id)
    organ_inst = instantiate_organ(prior, subj["acs"], subj["joints_world"], mode="same_linear")
    ari_ms = (time.perf_counter() - t_ari) * 1000.0

    gt_verts, gt_faces = subj["organs_world"][target_organ]
    gt_lms = subj.get("landmarks_world", {}).get(target_organ, {})
    gt_centroid = gt_verts.mean(axis=0)
    pred_centroid = organ_inst.vertices_world.mean(axis=0)
    same_err_mm = float(np.linalg.norm(pred_centroid - gt_centroid) * 10.0)
    sigma_pos_mm = [round(float(np.sqrt(max(v, 0.0)) * 10.0), 1) for v in organ_inst.var_pos]

    # Resolve specific clinical target point p_tar inside the real CT organ
    target_name, target_pt_world = _resolve_target_point(target_organ, target_rois, gt_lms, gt_verts)

    # 4) Organ-specific multi-window ATI on REAL patient skin & REAL rib cage!
    t_ati = time.perf_counter()
    skin_v, skin_f = subj["skin_world"]
    skel_pts = subj["skeleton_points_world"]
    cands, _ = find_organ_skin_candidates(
        organ=target_organ,
        target_world=target_pt_world,
        acs=subj["acs"],
        skin_verts=skin_v,
        skin_faces=skin_f,
        skel_pts=skel_pts,
        k_cand=3,
    )
    if not cands:
        raise HTTPException(status_code=500, detail=f"No valid skin window found for {target_organ} on {req.subject_id}")

    chosen_idx = max(0, min(len(cands) - 1, req.use_window_rank - 1))
    chosen = cands[chosen_idx]

    # Generate realistic sweeping animation frames with REAL rib occlusion & 2D B-mode slices!
    anim = build_probe_animation_frames(
        organ_verts_world=gt_verts,
        organ_faces=gt_faces,
        target_world=target_pt_world,
        skin_verts_world=skin_v,
        skin_faces=skin_f,
        skel_pts_world=skel_pts,
        candidate=chosen,
        acs=subj["acs"],
        origin_shift=shift,
        n_sweep_frames=24,
        n_fan_rays=33,
    )
    ati_ms = (time.perf_counter() - t_ati) * 1000.0

    cands_summary = [
        {
            "rank": c["rank"],
            "window_name": c["window_name"],
            "probe_type": c["probe_type"],
            "s_align": round(c["s_align"], 3),
            "d_skel_cm": round(c["d_skel_cm"], 2),
            "target_dist_cm": round(c["target_dist_cm"], 2),
            "score": round(c["score"], 3),
        }
        for c in cands
    ]

    return {
        "status": csg_status,
        "subject_id": req.subject_id,
        "query": req.query,
        "organ": target_organ,
        "organ_uberon_id": csg_out.organ_uberon_id or state.ontology.organ_uberon_ids.get(target_organ, ""),
        "target_name": target_name,
        "target_point": [round(float(x), 3) for x in (target_pt_world - shift)],
        "csg": csg_out.to_dict(),
        "ari": {
            "n_train_disjoint": prior.n_train_kept,
            "joints_used": organ_inst.joint_names_used,
            "same_centroid_err_mm": round(same_err_mm, 1),
            "sigma_pos_mm": sigma_pos_mm,
            "scale_hat": [round(float(x), 3) for x in organ_inst.scale_hat],
            "same_template_mesh": _pack_mesh(organ_inst.vertices_world, organ_inst.faces, shift),
            "same_centroid": [round(float(x), 3) for x in (pred_centroid - shift)],
            "gt_centroid": [round(float(x), 3) for x in (gt_centroid - shift)],
        },
        "ati": {
            "chosen_rank": chosen["rank"],
            "candidates": cands_summary,
            "animation": anim,
        },
        "runtime_ms": {
            "csg": round(csg_ms, 1),
            "ari": round(ari_ms, 1),
            "ati_and_rays": round(ati_ms, 1),
            "total": round((time.perf_counter() - t_total) * 1000.0, 1),
        },
    }


if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"[SAMe Demo] Listening on http://{host}:{port} | auth_enabled={auth.enabled}")
    uvicorn.run(app, host=host, port=port, log_level="info")
