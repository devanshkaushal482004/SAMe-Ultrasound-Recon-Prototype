#!/usr/bin/env bash
set -euo pipefail

# One-command setup for Oracle Cloud Always Free Ubuntu VM (ARM64 Ampere A1: 2 OCPU / 12 GB RAM).
# Run from the directory containing this script + unpacked SAMe bundle:
#   chmod +x setup_oracle.sh && ./setup_oracle.sh

echo "[1/5] Installing Docker & Compose plugin (if missing)..."
if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y ca-certificates curl gnupg
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER" || true
fi

echo "[2/5] Opening ports 80 and 443 in OS firewall (iptables/ufw)..."
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT || true
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT || true
if command -v netfilter-persistent >/dev/null 2>&1; then
  sudo netfilter-persistent save || true
fi
if command -v ufw >/dev/null 2>&1; then
  sudo ufw allow 80/tcp || true
  sudo ufw allow 443/tcp || true
fi

echo "[3/5] Detecting public IP for automatic free HTTPS (sslip.io)..."
PUB_IP=$(curl -s https://checkip.amazonaws.com || curl -s https://api.ipify.org || echo "")
if [ -z "$PUB_IP" ]; then
  read -rp "Enter your VM public IP: " PUB_IP
fi
DEFAULT_DOMAIN="${PUB_IP//./-}.sslip.io"

if [ ! -f .env ]; then
  read -rp "Domain for HTTPS [${DEFAULT_DOMAIN}]: " DOMAIN_IN
  DOMAIN="${DOMAIN_IN:-$DEFAULT_DOMAIN}"
  read -rp "App login username [devansh]: " USER_IN
  AUTH_USER="${USER_IN:-devansh}"
  while true; do
    read -rsp "App login password (min 8 chars): " AUTH_PW
    echo
    [ "${#AUTH_PW}" -ge 8 ] && break
    echo "Password too short — use at least 8 characters."
  done

  # Hash password with salted scrypt inside Python (plaintext is NEVER stored in .env!)
  PW_HASH=$(python3 -c '
import hashlib, secrets, sys
pw = sys.stdin.read().rstrip("\n")
salt = secrets.token_bytes(16)
dk = hashlib.scrypt(pw.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
print(f"scrypt${salt.hex()}${dk.hex()}")
' <<< "$AUTH_PW")
  SESSION_SECRET=$(python3 -c 'import secrets; print(secrets.token_hex(32))')

  cat > .env <<EOF
SAME_DOMAIN=${DOMAIN}
SAME_AUTH_USER=${AUTH_USER}
SAME_AUTH_PASSWORD_HASH=${PW_HASH}
SAME_SESSION_SECRET=${SESSION_SECRET}
EOF
  chmod 600 .env
  echo "Created secure .env (hashed password, chmod 600)."
else
  DOMAIN=$(grep '^SAME_DOMAIN=' .env | cut -d= -f2-)
  echo "Using existing .env (domain=${DOMAIN})."
fi

echo "[4/5] Building Docker image (pre-warming BGE-small ONNX) & starting HTTPS stack..."
sudo docker compose up -d --build

echo "[5/5] Done! Your 24/7 private HTTPS URL (works on phone anywhere):"
echo "  https://${DOMAIN}"
echo "  (Note: also add Ingress Rules for TCP 80 and 443 in Oracle Cloud Console -> VCN -> Security List!)"
