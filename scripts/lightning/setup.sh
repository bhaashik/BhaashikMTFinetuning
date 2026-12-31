#!/usr/bin/env bash
set -euo pipefail
umask 077
usage() {
cat <<'HELP'
Usage: bash setup.sh clone|cpu|gpu LAB
Examples (run from the extracted toolkit)
  bash setup.sh clone "$PWD/../my-lab"
  bash setup.sh cpu "$PWD/../my-lab"
  bash setup.sh gpu "$PWD/../my-lab"
clone downloads the three explicit refactor branches. cpu and gpu install separate
Python 3.12 virtual environments. cpu also installs a separate review environment.
Requires Git and Node 24. For GPU check driver compatibility first. The default
wheel is cu124. Set CUDA_WHEEL=cu126 for a compatible alternative with Torch 2.6.
Keep LAB on private persistent storage outside Git. Existing environments are reused.
HELP
}
case "${1:-}" in -h|--help) usage; exit;; clone|cpu|gpu) ;; *) usage;exit 2;; esac
[[ $# == 2 && -n "$2" ]] || { usage; exit 2; }
trap 'echo "Setup stopped at line $LINENO. Check the preceding error, disk, permissions, Python 3.12 and network. Preserve existing runs." >&2' ERR
tools=$(cd "$(dirname "$0")" && pwd -P)
mkdir -p "$2"; cd "$2"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then echo "Use a LAB outside Git."; exit 2; fi
lab=$PWD
if [[ $1 == clone ]]; then
  clone_repo() {
    if [[ -e $1 ]]; then echo "Existing $1 preserved. Checking its revision below."; return; fi
    GIT_LFS_SKIP_SMUDGE=1 git clone --branch "$2" "https://github.com/bhaashik/$1.git" "$1"
  }
  clone_repo BhaashikPyAlign refactor/reconcile-pyalign
  clone_repo BhaashikEmbedAlign refactor/corpus-alignment
  clone_repo BhaashikMTFinetuning refactor/parallel-data
fi
python3.12 "$tools/runner.py" "$lab"
[[ $1 != clone ]] || exit 0
node --version
if [[ $1 == gpu ]]; then
  nvidia-smi
  wheel=${CUDA_WHEEL:-cu124}
  [[ $wheel == cu124 || $wheel == cu126 ]] || { echo "Check PyTorch 2.6 wheel support.";exit 2; }
else
  wheel=cpu
  python3.12 -m venv review
  review/bin/python -m pip install ./BhaashikPyAlign
fi
python3.12 -m venv "$1"
py="$lab/$1/bin/python"
"$py" -m pip install --upgrade pip
"$py" -m pip install torch==2.6.0 --index-url "https://download.pytorch.org/whl/$wheel"
"$py" -m pip install -e './BhaashikMTFinetuning[train,publication,dev,web]' -e ./BhaashikEmbedAlign sortedcontainers fasttext-wheel==0.9.2 lxml psutil ipykernel nbclient numpy==1.26.4 pyarrow==18.1.0
"$py" -m pip check
"$py" -m ipykernel install --user --name "bhaashik-$1-$(basename "$lab" | tr -cd 'a-zA-Z0-9_-')"
echo "Ready. Run: \"$py\" \"$tools/$1.py\" start --lab \"$lab\""
