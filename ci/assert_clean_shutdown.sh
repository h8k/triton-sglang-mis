#!/usr/bin/env bash
set -euo pipefail

SERVER_LOG=${1:?usage: assert_clean_shutdown.sh SERVER_LOG}

if grep -Eiq 'segmentation fault|segfault' "${SERVER_LOG}"; then
  echo "Segfault marker found in ${SERVER_LOG}" >&2
  exit 1
fi
if grep -Eiq 'exit timeout.*expired|failed to stop models' "${SERVER_LOG}"; then
  echo "Triton shutdown timeout found in ${SERVER_LOG}" >&2
  exit 1
fi
if ! grep -Eq 'Found 0 live models' "${SERVER_LOG}"; then
  echo "Triton never reported zero live models in ${SERVER_LOG}" >&2
  exit 1
fi
if ! grep -Fq "successfully unloaded 'sglang_mis'" "${SERVER_LOG}"; then
  echo "SGLang model unload completion is missing from ${SERVER_LOG}" >&2
  exit 1
fi
