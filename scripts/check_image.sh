#!/usr/bin/env bash
# Build the production Dockerfile locally, then check that the image has the dependency
# versions pyproject.toml asks for and that the server boots on its pre-seeded database.
# Uses Apple's `container` (brew install container), not Docker. Needs Apple silicon and macOS 26+.
set -euo pipefail

# Homebrew's symlinked binary looks for its plugins in the wrong place, so call the real one
CONTAINER="$(brew --prefix container)/bin/container"
IMAGE="lattice-rag:check"
NAME="lattice-rag-check"
PORT="${PORT:-8099}"
cd "$(dirname "$0")/.."

"$CONTAINER" system start --install-root "$(brew --cellar container)/$(brew list --versions container | awk '{print $2}')" --enable-kernel-install
"$CONTAINER" build --cpus 4 --memory 3g --progress plain --tag "$IMAGE" .

"$CONTAINER" run --rm "$IMAGE" python -c '
from importlib.metadata import requires, version
from packaging.requirements import Requirement

bad = 0
for req in map(Requirement, requires("lattice-rag")):
    if req.marker and not req.marker.evaluate({"extra": ""}):
        continue
    ok = req.specifier.contains(version(req.name), prereleases=True)
    bad += not ok
    print("ok " if ok else "BAD", req.name, version(req.name), "wants", req.specifier)
raise SystemExit(bool(bad))
'

trap '"$CONTAINER" rm --force "$NAME" >/dev/null 2>&1 || true' EXIT
"$CONTAINER" run --detach --name "$NAME" --memory 2g --publish "127.0.0.1:$PORT:8000" "$IMAGE" >/dev/null
for _ in $(seq 60); do
  if health=$(curl -fsS "http://127.0.0.1:$PORT/health" 2>/dev/null); then
    echo "✓ image built, dependencies match, server answers: $health"
    exit 0
  fi
  sleep 1
done
echo "✗ the server did not answer /health within 60 s" >&2
"$CONTAINER" logs "$NAME" | tail -20 >&2
exit 1
