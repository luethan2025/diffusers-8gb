#!/bin/sh

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <notebook-path>" >&2
  exit 2
fi

script_dir="$(CDPATH= cd -P "$(dirname "$0" 2>/dev/null)" 2>/dev/null && pwd -P)" || exit 0
repo_root="$(git -C "$script_dir/.." rev-parse --show-toplevel 2>/dev/null)" || exit 0

git -C "$repo_root" update-index --no-skip-worktree -- "$1"
