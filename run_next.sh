#!/usr/bin/env bash
# Forwards to scripts/run.sh.

exec bash "$(dirname "$0")/scripts/run.sh" "$@"
