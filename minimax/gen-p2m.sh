#!/usr/bin/env bash
exec bash "$(dirname "${BASH_SOURCE[0]}")/lib/run_sam3d_entry.sh" p2m_gen.py "$@"
