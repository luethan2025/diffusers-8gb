#!/bin/sh

script_dir="$(CDPATH= cd -P "$(dirname "$0" 2>/dev/null)" 2>/dev/null && pwd -P)" || exit 0
repo_root="$(git -C "$script_dir/.." rev-parse --show-toplevel 2>/dev/null)" || exit 0

git -C "$repo_root" ls-files -z -- '*.ipynb' 2>/dev/null |
  xargs -0 -n 1 git -C "$repo_root" update-index --no-skip-worktree -- 2>/dev/null || true
