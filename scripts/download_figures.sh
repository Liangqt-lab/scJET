#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${1:-"$ROOT_DIR/figure_manifest.json"}"
LOG_DIR="$ROOT_DIR/logs"
MISSING_LOG="$LOG_DIR/missing_files.log"
ERROR_LOG="$LOG_DIR/download_errors.log"
CONTROL_PATH="/tmp/scjet_ssh_%C"
RETRIES="${SCJET_DOWNLOAD_RETRIES:-3}"
CONNECT_TIMEOUT="${SCJET_CONNECT_TIMEOUT:-15}"

mkdir -p "$LOG_DIR"
: > "$MISSING_LOG"
: > "$ERROR_LOG"

log_missing() {
  printf '%s\t%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >> "$MISSING_LOG"
}

log_error() {
  printf '%s\t%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >> "$ERROR_LOG"
}

manifest_rows() {
  python3 - "$MANIFEST" <<'PY'
import json
import sys

manifest_path = sys.argv[1]
with open(manifest_path, "r", encoding="utf-8") as handle:
    manifest = json.load(handle)

servers = manifest["servers"]
for figure in manifest["figures"]:
    server = servers[figure["server"]]
    fields = [
        figure["figure_id"],
        server["label"],
        server["user"],
        server["host"],
        str(server["port"]),
        server.get("password_env", ""),
        figure["remote_path"],
        figure["local_path"],
    ]
    print("\t".join(fields))
PY
}

run_ssh() {
  local password_env="$1"
  shift
  if [[ "${SCJET_USE_SSHPASS:-0}" == "1" && -n "$password_env" && -n "${!password_env:-}" ]] && command -v sshpass >/dev/null 2>&1; then
    SSHPASS="${!password_env}" sshpass -e ssh "$@"
  else
    ssh "$@"
  fi
}

run_scp() {
  local password_env="$1"
  shift
  if [[ "${SCJET_USE_SSHPASS:-0}" == "1" && -n "$password_env" && -n "${!password_env:-}" ]] && command -v sshpass >/dev/null 2>&1; then
    SSHPASS="${!password_env}" sshpass -e scp "$@"
  else
    scp "$@"
  fi
}

download_one() {
  local figure_id="$1"
  local server_label="$2"
  local user="$3"
  local host="$4"
  local port="$5"
  local password_env="$6"
  local remote_path="$7"
  local local_rel="$8"
  local local_path="$ROOT_DIR/$local_rel"
  local tmp_path="$local_path.tmp"

  if [[ "$remote_path" == *"..."* || "$remote_path" == *"…"* ]]; then
    log_missing "$figure_id	unresolved remote path	$server_label	$remote_path"
    printf 'SKIP %s: unresolved remote path\n' "$figure_id"
    return 0
  fi

  mkdir -p "$(dirname "$local_path")"

  if ! run_ssh "$password_env" -p "$port" \
      -o StrictHostKeyChecking=accept-new \
      -o ConnectTimeout="$CONNECT_TIMEOUT" \
      -o ServerAliveInterval=15 \
      -o ServerAliveCountMax=2 \
      -o ControlMaster=auto \
      -o ControlPersist=10m \
      -o ControlPath="$CONTROL_PATH" \
      "$user@$host" "test -f $(printf '%q' "$remote_path")"; then
    log_missing "$figure_id	missing remote file	$server_label	$remote_path"
    printf 'MISSING %s: %s\n' "$figure_id" "$remote_path"
    return 0
  fi

  local attempt=1
  while (( attempt <= RETRIES )); do
    rm -f "$tmp_path"

    if command -v rsync >/dev/null 2>&1; then
      if [[ "${SCJET_USE_SSHPASS:-0}" == "1" && -n "$password_env" && -n "${!password_env:-}" ]] && command -v sshpass >/dev/null 2>&1; then
        rsync_ssh="sshpass -e ssh -p $port -o StrictHostKeyChecking=accept-new -o ConnectTimeout=$CONNECT_TIMEOUT -o ControlMaster=auto -o ControlPersist=10m -o ControlPath=$CONTROL_PATH"
        SSHPASS="${!password_env}" rsync -av --partial \
          -e "$rsync_ssh" \
          "$user@$host:$remote_path" "$tmp_path" >> "$ERROR_LOG" 2>&1
        rsync_status=$?
      else
        rsync -av --partial \
          -e "ssh -p $port -o StrictHostKeyChecking=accept-new -o ConnectTimeout=$CONNECT_TIMEOUT -o ControlMaster=auto -o ControlPersist=10m -o ControlPath=$CONTROL_PATH" \
          "$user@$host:$remote_path" "$tmp_path" >> "$ERROR_LOG" 2>&1
        rsync_status=$?
      fi
      if [[ "$rsync_status" -eq 0 ]]; then
        mv "$tmp_path" "$local_path"
        printf 'OK %s: %s\n' "$figure_id" "$local_rel"
        return 0
      fi
      log_error "$figure_id	rsync attempt $attempt/$RETRIES failed	$server_label	$remote_path"
    fi

    if run_scp "$password_env" -P "$port" -p \
        -o StrictHostKeyChecking=accept-new \
        -o ConnectTimeout="$CONNECT_TIMEOUT" \
        -o ControlMaster=auto \
        -o ControlPersist=10m \
        -o ControlPath="$CONTROL_PATH" \
        "$user@$host:$remote_path" "$tmp_path" >> "$ERROR_LOG" 2>&1; then
      mv "$tmp_path" "$local_path"
      printf 'OK %s: %s\n' "$figure_id" "$local_rel"
      return 0
    fi

    log_error "$figure_id	scp attempt $attempt/$RETRIES failed	$server_label	$remote_path"
    sleep "$(( attempt < 5 ? attempt * 2 : 10 ))"
    attempt=$(( attempt + 1 ))
  done

  rm -f "$tmp_path"
  log_missing "$figure_id	download failed after retries	$server_label	$remote_path"
  printf 'FAILED %s: download failed after retries\n' "$figure_id"
  return 0
}

while IFS=$'\t' read -r figure_id server_label user host port remote_path local_rel; do
  download_one "$figure_id" "$server_label" "$user" "$host" "$port" "$remote_path" "$local_rel"
done < <(manifest_rows)

printf 'Done. Missing/skipped panels are recorded in %s\n' "$MISSING_LOG"
