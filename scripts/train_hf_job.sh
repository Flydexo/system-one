#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: scripts/train_hf_job.sh [--dry-run] OWNER/BUCKET [trainer flags...]

Launch committed System One code on an a10g-small. Requires a logged-in hf CLI.
The launcher creates a private bucket if missing, or uses the existing bucket.
HF_JOB_TIMEOUT defaults to 6h. HF_JOB_NAMESPACE selects the billing namespace.
Optional HF_TOKEN and TRACKIO_SERVER_URL are passed as job secrets by name.
Use python src/system_one/train.py --help for the trainer flags.
HELP
}

case "${1:-}" in -h|--help) usage; exit 0 ;; esac
dry=false
if [[ ${1:-} == --dry-run ]]; then dry=true; shift; fi
if [[ ! ${1:-} =~ ^[a-zA-Z0-9_-]+/[a-zA-Z0-9._-]+$ ]]; then usage >&2; exit 2; fi
bucket=$1
shift
if [[ ${1:-} == -- ]]; then shift; fi
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
revision=$(git rev-parse HEAD)
files=(src/system_one/{train,transformer,prefix_batches}.py)
if ! git diff --quiet "$revision" -- "${files[@]}"; then
    echo "Warning: uncommitted Python changes are excluded from this job." >&2
fi
run="system-one-$(date -u +%Y%m%dT%H%M%SZ)-${revision:0:8}-$RANDOM"
uri="hf://buckets/$bucket"
timeout=${HF_JOB_TIMEOUT:-6h}
image=pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel
options=(--flavor a10g-small --timeout "$timeout" --detach
         --label "revision=$revision" --volume "$uri:/artifacts")
if [[ -n ${HF_JOB_NAMESPACE:-} ]]; then options+=(--namespace "$HF_JOB_NAMESPACE"); fi
if [[ -n ${HF_TOKEN:-} ]]; then options+=(--secrets HF_TOKEN); fi
if [[ -n ${TRACKIO_SERVER_URL:-} ]]; then options+=(--secrets TRACKIO_SERVER_URL); fi

remote=$(cat <<'REMOTE'
set -euo pipefail
run=$1
shift
out="/artifacts/$run"
cd "$(mktemp -d)"
tar -xzf "$out/source.tar.gz"
export TRACKIO_DIR="$PWD/trackio"
mkdir -p "$TRACKIO_DIR"
# Trackio writes immutable fragments locally. Copy only closed files to the mount.
export TRACKIO_STORAGE_MODE=jsonl
mkdir -p "$out/trackio"
sync_logs() {
    (
        cd "$TRACKIO_DIR"
        shopt -s nullglob
        for file in inbox/*/*.jsonl; do
            [[ -f "$out/trackio/$file" ]] && continue
            mkdir -p "$out/trackio/${file%/*}" || exit 1
            cp "$file" "$out/trackio/$file" || exit 1
        done
    )
}
mkdir -p "$TRACKIO_DIR/inbox"
while sleep 30; do sync_logs || echo "Trackio sync failed, retrying" >&2; done &
sync_pid=$!
finish_logs() {
    kill "$sync_pid" 2>/dev/null || true
    wait "$sync_pid" 2>/dev/null || true
    sync_logs
    find "$TRACKIO_DIR/inbox" -name "*.jsonl" | wc -l > "$out/trackio/complete"
}
trap finish_logs EXIT
python -m pip install --no-cache-dir 'datasets>=4,<6' 'trackio>=0.47.1,<1'
python -u src/system_one/train.py --run-name "$run" "$@" --output-dir "$out"
REMOTE
)

printf 'Artifacts: %s/%s/\nHardware: a10g-small, timeout %s\nRevision: %s\n' "$uri" "$run" "$timeout" "$revision"
if "$dry"; then
    git archive "$revision" "${files[@]}" | tar -tf -
    bash -n -c "$remote"
    printf 'Trainer arguments:'
    printf ' %q' "$@"
    printf '\n'
    exit 0
fi
hf buckets create "$bucket" --private --exist-ok
git archive --format=tar.gz "$revision" "${files[@]}" | hf buckets cp - "$uri/$run/source.tar.gz"
hf jobs run "${options[@]}" "$image" bash -c "$remote" bash "$run" "$@"
