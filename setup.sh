#!/usr/bin/env bash
# Forwards to scripts/setup.sh.

exec bash "$(dirname "$0")/scripts/setup.sh" "$@"
