#!/usr/bin/env bash
# Build outside the checkout so ignored files never enter the distribution.
set -euo pipefail
out=${1:-dist}
if [[ -e "$out" || -L "$out" ]]; then
    echo "Choose a new output directory: $out already exists" >&2
    exit 1
fi
if [[ -n $(git status --porcelain --untracked-files=normal) ]]; then
    echo "Build from a clean checkout of the intended commit" >&2
    exit 1
fi
revision=$(git rev-parse --verify HEAD)
export SOURCE_DATE_EPOCH=$(git show -s --format=%ct "$revision")
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
# uv's built-in fast path can use the frontend version as the generator.
echo 'uv_build==0.12.5' > "$scratch/backend.txt"
for run in first second; do
    mkdir "$scratch/$run"
    git archive "$revision" | tar -xf - -C "$scratch/$run"
    (cd "$scratch/$run" && uv build --force-pep517 --no-sources \
        --build-constraints "$scratch/backend.txt")
done
(cd "$scratch/first/dist" && sha256sum ./*.whl ./*.tar.gz > SHA256SUMS)
(cd "$scratch/second/dist" && sha256sum --check "$scratch/first/dist/SHA256SUMS")
mkdir -- "$out"
cp "$scratch/first/dist/"{*.whl,*.tar.gz,SHA256SUMS} "$out/"
echo "Built $revision"
cat "$out/SHA256SUMS"
