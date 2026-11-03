#!/usr/bin/env bash
# Compatibility wrapper. New scripts should source include_medzero_paths.sh.
_MEDZERO_COMPAT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${_MEDZERO_COMPAT_DIR}/include_medzero_paths.sh"
unset _MEDZERO_COMPAT_DIR
