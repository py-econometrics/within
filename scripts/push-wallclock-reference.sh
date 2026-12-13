#!/usr/bin/env bash
# Push a changed benches/wallclock_reference.json on a new branch for review
# (#147). Used by the Perf Reference and Perf Alert workflows. A bot cannot open
# the pull request itself (its pull requests do not run the required checks),
# so this prints a link for a maintainer to open it.
#
# Usage: push-wallclock-reference.sh <branch> <best_ns> <source_sha>
set -euo pipefail

branch="$1"
best_ns="$2"
source_sha="$3"
ref_file="benches/wallclock_reference.json"
summary="${GITHUB_STEP_SUMMARY:-/dev/null}"

if git diff --quiet -- "$ref_file"; then
  printf 'Measured %s ns; within the refresh floor, so the reference is unchanged and no branch was pushed.\n' \
    "$best_ns" | tee -a "$summary"
  exit 0
fi

if git ls-remote --exit-code --heads origin "$branch" >/dev/null; then
  printf 'Branch `%s` already exists; nothing pushed. Open or merge its pull request.\n' \
    "$branch" | tee -a "$summary"
  exit 0
fi

git config user.name "github-actions[bot]"
git config user.email "github-actions[bot]@users.noreply.github.com"
git switch -c "$branch"
git add "$ref_file"
git commit -m "chore(perf): refresh wall-clock reference to ${best_ns}ns (#147)" -m "Measured on ${source_sha}."
git push origin "$branch"

repo_url="${GITHUB_SERVER_URL:-https://github.com}/${GITHUB_REPOSITORY:-}"
printf 'Pushed a reference of %s ns, measured on `%s`, to `%s`.\n\n[Open the pull request](%s/compare/main...%s?expand=1) — opening it yourself runs the required checks, which a bot-opened pull request cannot.\n' \
  "$best_ns" "$source_sha" "$branch" "$repo_url" "$branch" | tee -a "$summary"
