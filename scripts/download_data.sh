#!/usr/bin/env bash
# Download all public data used in the project into data/raw/.
# Safe to re-run: every step skips or resumes files that already exist.
#
#   bash scripts/download_data.sh            # everything
#   bash scripts/download_data.sh challenge  # one part: challenge | ptbxl | code15 | evalcode
#
# Sizes: Challenge 2021 training (6 sources used) ~12 GB, CODE-15% 2 parts ~5.4 GB.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
JOBS="${JOBS:-4}"                    # parallel downloads; PhysioNet throttles aggressive clients
CODE15_PARTS="${CODE15_PARTS:-0 1}"  # which CODE-15% HDF5 parts to fetch (~2.7 GB each)
mkdir -p "$RAW"

challenge() {
  # PhysioNet Challenge 2021 v1.0.3, open access (CC BY 4.0). No zip is offered and
  # recursive mirroring silently drops files under server throttling, so download
  # file-by-file against the official SHA256SUMS manifest and repeat until every
  # file verifies. PTB and INCART are skipped.
  local base="https://physionet.org/files/challenge-2021/1.0.3"
  local out="$RAW/challenge2021"
  local man="$RAW/manifests/challenge2021_SHA256SUMS.txt"
  local want="$RAW/manifests/challenge2021_used.sha256"
  mkdir -p "$out" "$RAW/manifests"
  [ -s "$man" ] || wget -q -O "$man" "$base/SHA256SUMS.txt"
  # Keep the six sources; paths become relative to $out (strip "training/").
  grep -E ' training/(chapman_shaoxing|cpsc_2018|cpsc_2018_extra|georgia|ningbo|ptb-xl)/' "$man" \
    | sed 's| training/| |' > "$want"

  local pass bad
  for pass in 1 2 3 4 5 6; do
    bad="$RAW/manifests/challenge2021_bad.txt"
    # Hash-check in parallel; collect files that are missing or corrupt.
    (cd "$out" && xargs -a "$want" -d '\n' -n 2000 -P 32 sh -c \
        'printf "%s\n" "$@" | sha256sum -c --quiet 2>/dev/null || true' _) \
      | grep -E ': (FAILED|FAILED open or read)$' | sed -E 's/: FAILED.*$//' > "$bad" || true
    local n; n=$(wc -l < "$bad")
    echo "challenge2021 pass $pass: $n files missing or corrupt"
    [ "$n" -eq 0 ] && break
    (cd "$out" && xargs -a "$bad" -P "$JOBS" -I{} sh -c \
      'mkdir -p "$(dirname "$1")" && wget -q --tries=10 --waitretry=10 --timeout=60 -O "$1.part" "$2/training/$1" && mv "$1.part" "$1" || rm -f "$1.part"' _ {} "$base")
  done
  [ "$(wc -l < "$bad")" -eq 0 ] || { echo "challenge2021: files still failing, see $bad" >&2; return 1; }
  echo "challenge2021: $(find "$out" -name '*.hea' | wc -l) header files, all verified"
}

ptbxl() {
  # Original PTB-XL metadata: human-validation flag and per-statement likelihoods.
  # Signals are already in the Challenge copy, so only the CSVs are needed.
  local out="$RAW/ptbxl_meta"
  mkdir -p "$out"
  for f in ptbxl_database.csv scp_statements.csv; do
    wget -q -N -P "$out" "https://physionet.org/files/ptb-xl/1.0.3/$f"
  done
  echo "ptbxl_meta: $(ls "$out")"
}

code15() {
  # CODE-15% (Zenodo record 4916206, CC BY 4.0): labels CSV + selected HDF5 parts.
  local out="$RAW/code15"
  local api="https://zenodo.org/api/records/4916206/files"
  mkdir -p "$out"
  wget -q -c -O "$out/exams.csv" "$api/exams.csv/content"
  for p in $CODE15_PARTS; do
    if [ ! -f "$out/exams_part$p.hdf5" ]; then
      wget -q -c -O "$out/exams_part$p.zip" "$api/exams_part$p.zip/content"
      unzip -q -o "$out/exams_part$p.zip" -d "$out" && rm "$out/exams_part$p.zip"
    fi
  done
  echo "code15: $(ls "$out")"
}

evalcode() {
  # Official Challenge 2021 scoring code and reward-matrix weights.
  local out="$ROOT/third_party/evaluation-2021"
  if [ ! -d "$out/.git" ]; then
    git clone -q --depth 1 https://github.com/physionetchallenges/evaluation-2021 "$out"
  fi
  echo "evalcode: $(ls "$out")"
}

if [ $# -eq 0 ]; then
  evalcode; ptbxl; code15; challenge
else
  for part in "$@"; do "$part"; done
fi
