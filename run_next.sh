#!/usr/bin/env bash
# Kept so that older notebook cells keep working. The stages live in scripts/run.sh.
exec bash "$(dirname "$0")/scripts/run.sh" "$@"
