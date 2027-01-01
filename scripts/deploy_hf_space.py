"""One-command uploader to deploy SAMe 3D Live Simulator to a Private Hugging Face Docker Space.

Prerequisites (run once locally):
  1. Create a free account at https://huggingface.co and generate a WRITE token at:
     https://huggingface.co/settings/tokens
  2. Run:
     .\.venv\Scripts\python.exe scripts\deploy_hf_space.py --repo-id <your-username>/same-3d-simulator --auth-user <login-user> --auth-password <strong-password>

Or set env vars `HF_TOKEN`, `SAME_AUTH_USER`, `SAME_AUTH_PASSWORD` (safer — avoids shell history!).
Never commits passwords or tokens to Git or Space source files: credentials are stored strictly
as encrypted Hugging Face Space Secrets!
"""

from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]

HF_SPACE_README = """---
title: SAMe 3D Ultrasound Simulator
emoji: "\U0001FA7A"
colorFrom: teal
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# SAMe · Interactive 3D Ultrasound Initialization Simulator

Private, authenticated interactive prototype built from:
- **SAMe** (*arXiv:2604.25646v2*, Zhang et al. 2026)
- **CSG:** Stanford `zou-lab/MedCaseReasoning` (MIT) + Uberon `basic.obo` (CC BY 3.0) + Faiss BGE-small
- **ARI/ATI:** `102` real human CT scans from **TotalSegmentator v2.0.1** (Zenodo `10.5281/zenodo.10047263`, CC BY 4.0)

*Disclaimer: Software simulation only. 2D B-mode views are CT-simulated acoustic cross-sections, not real patient ultrasound.*
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy SAMe 3D Simulator to a Private Hugging Face Docker Space.")
    parser.add_argument("--repo-id", required=True, help="e.g. yourname/same-3d-simulator")
    parser.add_argument("--public", action="store_true", help="Create as public Space (default: Private double-lock!).")
    parser.add_argument("--auth-user", default=os.environ.get("SAME_AUTH_USER", ""), help="App login username.")
    parser.add_argument("--auth-password", default=os.environ.get("SAME_AUTH_PASSWORD", ""), help="App login password.")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""), help="HF write token (or use cached hf login).")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi(token=args.token or None)
    try:
        who = api.whoami()
        print(f"[HF] Authenticated as: {who.get('name')}")
    except Exception as exc:
        print(f"ERROR: Not logged into Hugging Face ({exc}). Pass --token <hf_write_token> or set $env:HF_TOKEN.")
        return 1

    auth_user = args.auth_user.strip() or input("App login username: ").strip()
    auth_pw = args.auth_password or getpass.getpass("App login password: ")
    if not auth_user or len(auth_pw) < 6:
        print("ERROR: Username required and password should be at least 6 characters.")
        return 1

    # Hash password locally with salted scrypt so even HF Space Secrets never store plaintext!
    sys.path.insert(0, str(ROOT))
    from same_proto.viewer.auth import hash_password

    pw_hash = hash_password(auth_pw)
    session_secret = secrets.token_hex(32)

    is_private = not args.public
    print(f"[1/4] Creating/verifying Docker Space '{args.repo_id}' (private={is_private})...")
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="space",
        space_sdk="docker",
        private=is_private,
        exist_ok=True,
    )

    print("[2/4] Setting encrypted Space Secrets (hashed password + session signing key)...")
    api.add_space_secret(repo_id=args.repo_id, key="SAME_AUTH_USER", value=auth_user)
    api.add_space_secret(repo_id=args.repo_id, key="SAME_AUTH_PASSWORD_HASH", value=pw_hash)
    api.add_space_secret(repo_id=args.repo_id, key="SAME_SESSION_SECRET", value=session_secret)

    # Write Space README.md with required Docker YAML frontmatter
    stage_readme = ROOT / ".hf_space_readme.tmp"
    stage_readme.write_text(HF_SPACE_README, encoding="utf-8")
    try:
        print("[3/4] Uploading lightweight runtime files (~58 MB total; zero raw datasets)...")
        api.upload_file(path_or_fileobj=str(stage_readme), path_in_repo="README.md", repo_id=args.repo_id, repo_type="space")
        for f in ("Dockerfile", ".dockerignore", "requirements-hf.txt"):
            api.upload_file(path_or_fileobj=str(ROOT / f), path_in_repo=f, repo_id=args.repo_id, repo_type="space")
        api.upload_file(
            path_or_fileobj=str(ROOT / "scripts" / "run_demo_app.py"),
            path_in_repo="scripts/run_demo_app.py",
            repo_id=args.repo_id,
            repo_type="space",
        )
        api.upload_folder(
            folder_path=str(ROOT / "same_proto"),
            path_in_repo="same_proto",
            repo_id=args.repo_id,
            repo_type="space",
            ignore_patterns=["**/__pycache__/**", "**/*.pyc"],
        )
        api.upload_folder(
            folder_path=str(ROOT / "data" / "processed" / "csg"),
            path_in_repo="data/processed/csg",
            repo_id=args.repo_id,
            repo_type="space",
        )
        api.upload_folder(
            folder_path=str(ROOT / "data" / "processed" / "ari_totalseg"),
            path_in_repo="data/processed/ari_totalseg",
            repo_id=args.repo_id,
            repo_type="space",
        )
    finally:
        stage_readme.unlink(missing_ok=True)

    owner, name = args.repo_id.split("/", 1)
    direct_url = f"https://{owner}-{name}.hf.space".lower().replace("_", "-")
    print("\n[4/4] UPLOAD COMPLETE!")
    print(f"  Space dashboard : https://huggingface.co/spaces/{args.repo_id}")
    print(f"  Direct phone URL: {direct_url}")
    print("  Wait ~2-4 minutes for the first Docker build to finish, then open the URL and sign in!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
