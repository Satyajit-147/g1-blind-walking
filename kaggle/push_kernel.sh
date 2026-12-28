#!/bin/bash
# Push a notebook from kaggle/ to any Kaggle account and start it (same as Save & Run All).
#
# The account comes from KAGGLE_API_TOKEN if it is set, otherwise from ~/.kaggle/access_token.
# Type the token without it landing in shell history:
#   read -rs KAGGLE_API_TOKEN && export KAGGLE_API_TOKEN
#
# Kaggle limits a notebook to 1 MB, so larger files (checkpoints) go in a private dataset on
# the same account. Give its slug and files after the notebook; it is created if missing and
# attached to the notebook (the files appear under /kaggle/input/).
#
# Usage: kaggle/push_kernel.sh <kernel slug> <notebook in kaggle/> [<dataset slug> <file>...]
#   kaggle/push_kernel.sh g1-walk-nodr-warm 04_walk_nodr_warm.ipynb \
#     g1-warmstart-blind43 runs/kaggle_g1_blind_s43/2026-12-21_10-42-34_rough_blind_s43/model_9959.pt
set -euo pipefail

slug=$1 nb=$2
shift 2
dataset=${1:-}
[[ -n $dataset ]] && shift
kaggle() { uvx --with six kaggle "$@"; }

# The kernel id must start with the token's own username; ask Kaggle which account it is.
user=$(uvx --with six --from kaggle python -c "from kaggle.api.kaggle_api_extended import KaggleApi; \
a = KaggleApi(); a.authenticate(); print(a.get_config_value('username'))" | tail -1)
read -rp "Push $nb to Kaggle account '$user' as $user/$slug? [y/N] " ok
[[ $ok == [yY] ]] || { echo "Not pushed."; exit 1; }

here=$(cd "$(dirname "$0")" && pwd)
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

sources="[]"
if [[ -n $dataset ]]; then
  if kaggle datasets status "$user/$dataset" 2>/dev/null | grep -q ready; then
    echo "Dataset $user/$dataset already exists."
  else
    mkdir "$dir/data"
    cp "$@" "$dir/data/"
    cat > "$dir/data/dataset-metadata.json" <<EOF
{"title": "$dataset", "id": "$user/$dataset", "licenses": [{"name": "CC0-1.0"}]}
EOF
    kaggle datasets create -p "$dir/data"  # private unless --public is given
    for _ in $(seq 60); do
      kaggle datasets status "$user/$dataset" 2>/dev/null | grep -q ready && break
      sleep 5
    done
    kaggle datasets status "$user/$dataset" | grep -q ready || { echo "Dataset not ready."; exit 1; }
  fi
  sources="[\"$user/$dataset\"]"
fi

mkdir "$dir/kernel"
cp "$here/$nb" "$dir/kernel/"
cat > "$dir/kernel/kernel-metadata.json" <<EOF
{
  "id": "$user/$slug",
  "title": "$slug",
  "code_file": "$nb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": $sources,
  "competition_sources": [],
  "kernel_sources": []
}
EOF

kaggle kernels push -p "$dir/kernel" --accelerator NvidiaTeslaT4
kaggle kernels status "$user/$slug"
