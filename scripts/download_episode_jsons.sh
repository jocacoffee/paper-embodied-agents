#!/usr/bin/env bash
# Download ONLY the episode JSON files (no images) for the given families of EmbodiedMemory-Bench.
# Usage: scripts/download_episode_jsons.sh interaction_experience experience_generalization
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REV="30fa72950fcb0143316dc55e8f9339ce0a95413d"   # dataset commit pinned 2026-11-25
BASE="https://huggingface.co/datasets/lzLiang/EmbodiedMemoryBench/resolve/$REV"
MAN="$ROOT/data/manifests"
OUT="$ROOT/data/raw/emembench"
mkdir -p "$MAN" "$OUT"

for fam in "$@"; do
  curl -sfL -m 120 -o "$MAN/$fam.jsonl" "$BASE/manifests/$fam.jsonl"
  # episode_json path, e.g. episodes/interaction_experience/<ep>/<ep>.json
  uv run python -I -c '
import json,sys
for l in open(sys.argv[1]):
    print(json.loads(l)["organized_view"]["episode_json"])
' "$MAN/$fam.jsonl" > "$MAN/$fam.paths"
  echo "$fam: $(wc -l < "$MAN/$fam.paths") episodes"
  xargs -P 4 -I{} sh -c '
    dst="$1/$(basename "$2")"
    [ -s "$dst" ] || curl -sfL --retry 3 -m 120 -o "$dst" "$0/$2"
  ' "$BASE" "$OUT" {} < "$MAN/$fam.paths"
done

{
  echo "source: $BASE (revision: $REV)"
  echo "downloaded: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "families: $*"
} > "$MAN/SOURCE.txt"
echo "files: $(ls "$OUT" | wc -l)  size: $(du -sh "$OUT" | cut -f1)"
