#!/bin/bash
# ============================================================
# start_local.sh — Khởi động Legal QA System (local)
# Chạy sau khi đã SSH vào RunPod và start vLLM + BGE
# ============================================================

set -e
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

PROJECT_DIR="$HOME/legal-qa"
VENV="$PROJECT_DIR/venv/backend/bin/activate"

echo ""
echo "=================================================="
echo "   Legal QA System — Startup Script"
echo "=================================================="
echo ""

# ── BƯỚC 3: Update URLs ────────────────────────────────────
echo -e "${YELLOW}[BƯỚC 3] Cập nhật RunPod URLs${NC}"
echo ""

echo "Paste URL vLLM (port 8000) — VD: https://xxx-8000.proxy.runpod.net"
read -r LLM_URL
LLM_URL="${LLM_URL%/}"   # bỏ trailing slash
sed -i "s|LLM_BASE_URL=.*|LLM_BASE_URL=${LLM_URL}/v1|" "$PROJECT_DIR/backend/.env"
echo -e "${GREEN}✅ LLM_BASE_URL = ${LLM_URL}/v1${NC}"

echo ""
echo "Paste URL BGE server (port 8001) — VD: https://xxx-8001.proxy.runpod.net"
read -r BGE_URL
BGE_URL="${BGE_URL%/}"
sed -i "s|BGE_API_URL=.*|BGE_API_URL=${BGE_URL}|" "$PROJECT_DIR/backend/.env"
echo -e "${GREEN}✅ BGE_API_URL = ${BGE_URL}${NC}"

# Test kết nối nhanh
echo ""
echo "Đang kiểm tra kết nối RunPod..."
if curl -sf "${LLM_URL}/v1/models" > /dev/null 2>&1; then
    echo -e "${GREEN}✅ vLLM đang chạy${NC}"
else
    echo -e "${RED}⚠️  Không kết nối được vLLM — kiểm tra lại URL hoặc chờ Pod khởi động${NC}"
fi

if curl -sf "${BGE_URL}/" > /dev/null 2>&1; then
    echo -e "${GREEN}✅ BGE server đang chạy${NC}"
else
    echo -e "${RED}⚠️  Không kết nối được BGE server — kiểm tra lại URL${NC}"
fi

# ── BƯỚC 4: Infrastructure + Backend ──────────────────────
echo ""
echo -e "${YELLOW}[BƯỚC 4] Khởi động infrastructure (Redis + MongoDB + Elasticsearch)${NC}"
cd "$PROJECT_DIR"
docker compose -f docker-compose.infra.yml up -d
echo -e "${GREEN}✅ Infrastructure đang chạy${NC}"

# Chờ Elasticsearch sẵn sàng
echo "Chờ Elasticsearch khởi động..."
for i in {1..15}; do
    if curl -sf http://localhost:9200/_cluster/health > /dev/null 2>&1; then
        echo -e "${GREEN}✅ Elasticsearch sẵn sàng${NC}"
        break
    fi
    sleep 2
done

echo ""
echo -e "${YELLOW}[BƯỚC 4] Khởi động Backend (FastAPI :8002)${NC}"
source "$VENV"
cd "$PROJECT_DIR/backend"
PYTHONPATH="$PROJECT_DIR/backend" python src/app.py &
BACKEND_PID=$!
echo -e "${GREEN}✅ Backend PID: $BACKEND_PID${NC}"

# Chờ backend sẵn sàng
echo "Chờ backend khởi động..."
for i in {1..15}; do
    if curl -sf http://localhost:8002/ > /dev/null 2>&1; then
        echo -e "${GREEN}✅ Backend sẵn sàng tại http://localhost:8002${NC}"
        break
    fi
    sleep 1
done

# ── BƯỚC 5: Chatbot UI ────────────────────────────────────
echo ""
echo -e "${YELLOW}[BƯỚC 5] Khởi động Chatbot UI (Streamlit :8501)${NC}"
cd "$PROJECT_DIR/chatbot-ui"
streamlit run chat_interface.py \
    --server.port "${UI_PORT:-8501}" \
    --server.address "${UI_ADDRESS:-127.0.0.1}" \
    --theme.base light &
UI_PID=$!
echo -e "${GREEN}✅ Chatbot UI PID: $UI_PID${NC}"

echo ""
echo "=================================================="
echo -e "${GREEN}🚀 Hệ thống đã khởi động!${NC}"
echo "   Chatbot UI : http://localhost:8501"
echo "   Backend API: http://localhost:8002/docs"
echo "=================================================="
echo ""
echo "Nhấn Ctrl+C để dừng toàn bộ hệ thống..."

# Bắt Ctrl+C để dừng tất cả
cleanup() {
    echo ""
    echo -e "${YELLOW}Đang dừng hệ thống...${NC}"
    kill $BACKEND_PID $UI_PID 2>/dev/null
    cd "$PROJECT_DIR"
    docker compose -f docker-compose.infra.yml stop
    echo -e "${GREEN}✅ Đã dừng tất cả. Nhớ Stop Pod RunPod để tiết kiệm tiền!${NC}"
    exit 0
}
trap cleanup SIGINT SIGTERM

# Giữ script chạy
wait
