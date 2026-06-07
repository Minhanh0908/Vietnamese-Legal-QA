#!/bin/bash
echo "Paste RunPod URL mới vào (VD: https://xxx-8000.proxy.runpod.net):"
read URL
sed -i "s|LLM_BASE_URL=.*|LLM_BASE_URL=${URL}/v1|" ~/legal-qa/backend/.env
echo "Đã cập nhật!"
grep LLM_BASE_URL ~/legal-qa/backend/.env
