#!/usr/bin/env bash
# Configure scoped passwordless sudo for Local Linux Hardware Q&A Assistant.
# Grants read-only access ONLY to dmidecode for memory, bios, and baseboard queries.

set -euo pipefail

SUDOERS_FILE="/etc/sudoers.d/hw-assistant"
TARGET_USER="${SUDO_USER:-${USER}}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Error: Please run this script with sudo: sudo $0" >&2
  exit 1
fi

if [[ -z "${TARGET_USER}" || "${TARGET_USER}" == "root" ]]; then
  echo "Warning: Configuring for user '${TARGET_USER}'. Pass target user if needed: SUDO_USER=alice sudo $0"
fi

DMIDECODE_BIN="$(command -v dmidecode || true)"
if [[ -z "${DMIDECODE_BIN}" ]]; then
  echo "Error: dmidecode binary not found. Install it first (e.g., sudo apt install dmidecode)." >&2
  exit 1
fi

TMP_FILE="$(mktemp)"
trap 'rm -f "${TMP_FILE}"' EXIT

cat > "${TMP_FILE}" <<EOF
# Scoped read-only hardware inspection permissions for Local Linux Hardware Q&A Assistant
Defaults:${TARGET_USER} !requiretty
${TARGET_USER} ALL=(root) NOPASSWD: ${DMIDECODE_BIN} -t memory, ${DMIDECODE_BIN} -t bios, ${DMIDECODE_BIN} -t baseboard\,bios
EOF

chmod 0440 "${TMP_FILE}"

if ! visudo -c -f "${TMP_FILE}" >/dev/null; then
  echo "Error: Generated sudoers syntax check failed. Aborting without modifying /etc/sudoers.d." >&2
  exit 1
fi

install -m 0440 -o root -g root "${TMP_FILE}" "${SUDOERS_FILE}"

echo "Successfully installed ${SUDOERS_FILE} for user '${TARGET_USER}'."
echo "Testing non-interactive dmidecode access..."
if su -s /bin/bash "${TARGET_USER}" -c "sudo -n ${DMIDECODE_BIN} -t bios >/dev/null 2>&1"; then
  echo "Verification passed: passwordless dmidecode is active."
else
  echo "Note: Verification command did not succeed for ${TARGET_USER}; check 'sudo -l' as ${TARGET_USER}."
fi
