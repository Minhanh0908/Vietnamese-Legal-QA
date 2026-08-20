#!/bin/bash
set -e
cd "$(dirname "$0")"
streamlit run chat_interface.py \
    --server.port "${UI_PORT:-8501}" \
    --server.address "${UI_ADDRESS:-127.0.0.1}" \
    --theme.base light