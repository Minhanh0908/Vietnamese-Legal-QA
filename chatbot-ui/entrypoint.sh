#!/bin/bash
set -e
cd "$(dirname "$0")"
streamlit run chat_interface.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --theme.base light