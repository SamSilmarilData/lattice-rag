#!/usr/bin/env bash
# The PR gate's lint job: Ruff, Mypy and the dependency audit. Stops at the first failure and
# exits with its code, so run it bare: a pipe (`| tail`) would hide that code.
#
#     scripts/check.sh          # everything the lint job runs
#     scripts/check.sh audit    # only the dependency audit, as audit.yml does daily
set -euo pipefail
cd "$(dirname "$0")/.."
# The project's own tools when there is a virtualenv; CI installs them globally
[ -d .venv/bin ] && export PATH="$PWD/.venv/bin:$PATH"

step() {
  echo "==> $1 $2"
  "$@"
}

code() {
  step ruff check src tests scripts
  step ruff format --check src tests scripts
  step mypy src scripts
}

audit() {
  local ignored
  # Accepted advisories, each with its reason
  ignored="$(awk '{sub(/#.*/, "")} NF {print "--ignore-vuln", $1}' .github/pip-audit-ignore.txt)"
  # shellcheck disable=SC2086  # one word per option and id
  step pip-audit --skip-editable $ignored
}

case "${1:-all}" in
  all) code; audit ;;
  audit) audit ;;
  *) echo "usage: scripts/check.sh [audit]" >&2; exit 2 ;;
esac
echo "All checks passed"
