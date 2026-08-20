# Vietnamese Legal QA — Hệ thống AI hỏi đáp hành chính công Việt Nam

Hệ thống hỏi đáp tự động về thủ tục hành chính và văn bản pháp luật Việt Nam, xây dựng theo kiến trúc **RAG (Retrieval-Augmented Generation)** hai giai đoạn: truy xuất lai (hybrid retrieval) + tái xếp hạng (reranking), kết hợp LLM để sinh câu trả lời có căn cứ pháp lý rõ ràng, giảm thiểu hiện tượng ảo giác (hallucination).

## Mục lục

- [Tính năng chính](#tính-năng-chính)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Kết quả thực nghiệm](#kết-quả-thực-nghiệm)
- [Bộ dữ liệu](#bộ-dữ-liệu)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt & chạy thử](#cài-đặt--chạy-thử)
- [API](#api)
- [Công nghệ sử dụng](#công-nghệ-sử-dụng)

## Tính năng chính

- **Hỏi đáp có căn cứ pháp lý**: mỗi câu trả lời đi kèm trích dẫn cụ thể (tên văn bản, điều/khoản/điểm) thay vì chỉ trả lời chung chung.
- **Truy xuất lai (hybrid retrieval)**: kết hợp tìm kiếm từ khóa (BM25) và tìm kiếm ngữ nghĩa (dense embedding) để vừa bắt được số hiệu văn bản/thuật ngữ chính xác, vừa hiểu được ý định câu hỏi diễn đạt tự nhiên.
- **Tái xếp hạng bằng cross-encoder fine-tuned** riêng trên dữ liệu hành chính công tiếng Việt, giúp lọc nhiễu trước khi đưa vào LLM.
- **Định tuyến câu hỏi**: tự động phân biệt câu hỏi pháp luật với câu hỏi giao tiếp thông thường (chitchat) để tránh chạy toàn bộ pipeline không cần thiết.
- **Đa lượt hội thoại**: hiểu ngữ cảnh các câu hỏi nối tiếp nhờ cơ chế viết lại câu hỏi (query rewrite) dựa trên lịch sử chat.
- **Cơ chế fallback nhiều tầng**: khi LLM chính (Qwen) lỗi hoặc quá tải, hệ thống tự chuyển sang LLM dự phòng (OpenAI), đảm bảo luôn có phản hồi.

## Kiến trúc hệ thống

Hệ thống được thiết kế theo 4 giai đoạn xử lý tuần tự:

```mermaid
flowchart TD
    A["1. Định tuyến & cải thiện truy vấn<br/>GPT-4o-mini: phân loại legal/chitchat,<br/>viết lại câu hỏi thành standalone query"]
    B["2. Truy xuất lai (Hybrid Retrieval)<br/>BM25 (Elasticsearch, top-100) +<br/>Dense BGE-M3 (Qdrant Cloud, top-100)<br/>→ fusion tuyến tính α·dense + (1-α)·sparse"]
    C["3. Tái xếp hạng (Reranking)<br/>BGE-reranker-v2-m3 fine-tuned<br/>bằng hard negative mining<br/>top-50 → top-5"]
    D["4. Sinh câu trả lời (Generation)<br/>Qwen2.5-7B-Instruct qua vLLM<br/>Prompt có cấu trúc:<br/>CĂN CỨ PHÁP LÝ → NỘI DUNG → KẾT LUẬN"]
    A --> B --> C --> D
```

**Chi tiết từng giai đoạn**:

1. **Định tuyến & cải thiện truy vấn**: `GPT-4o-mini` phân loại câu hỏi thành `legal` hoặc `chitchat`; nếu là câu hỏi pháp luật, mô hình viết lại câu hỏi thành một câu độc lập (standalone), có tính đến lịch sử hội thoại gần nhất.
2. **Truy xuất sơ bộ (lai)**: song song chạy BM25 trên Elasticsearch (văn bản đã tách từ bằng `underthesea`) và tìm kiếm dense trên Qdrant Cloud bằng embedding `BAAI/BGE-M3` (1024 chiều, hỗ trợ ngữ cảnh tới 8192 token); hai danh sách kết quả được chuẩn hóa min-max rồi hợp nhất theo công thức `score = α·score_dense + (1-α)·score_sparse`.
3. **Tái xếp hạng**: top-50 ứng viên được đưa qua `bge-reranker-v2-m3` đã fine-tune bằng kỹ thuật hard negative mining trên dữ liệu hành chính công, giữ lại 5 đoạn văn bản liên quan nhất.
4. **Sinh câu trả lời**: top-5 đoạn văn bản được đưa vào LLM (`Qwen2.5-7B-Instruct`, phục vụ qua vLLM) cùng prompt yêu cầu cấu trúc trả lời chặt chẽ (`[CĂN CỨ PHÁP LÝ]` → `[NỘI DUNG]` → `[KẾT LUẬN]`) và trả về JSON kèm danh sách chunk thực sự được sử dụng, giúp giao diện chỉ hiển thị đúng nguồn liên quan.

Các tham số truy xuất/rerank (`TOP_K_SEARCH`, `TOP_K_RERANK`, hệ số fusion `alpha`) có thể tinh chỉnh qua biến môi trường hoặc trực tiếp trong code.

### Sơ đồ triển khai

```
Người dùng ⇄ Chatbot UI (Streamlit, :8501) ⇄ Backend API (FastAPI, :8002)
                                                  │
                    ┌─────────────────┬──────────┼──────────┬─────────────────┐
                    ▼                 ▼          ▼          ▼                 ▼
                MongoDB           Redis     Elasticsearch  Qdrant Cloud   OpenAI API
              (lịch sử chat)   (session)     (BM25 index)  (dense/sparse   (router/
                                                             embedding)     rewrite/
                                                                            fallback)
                                                       │
                                                       ▼
                                          BGE API Server + Qwen2.5-7B (vLLM)
                                          — self-hosted trên RunPod GPU (RTX 3090, 24GB)
```

## Kết quả thực nghiệm

Đánh giá trên tập test gồm **443 câu hỏi** (trích từ bộ dữ liệu QA tự xây dựng).

### Hiệu năng truy xuất (K = 20)

| Phương pháp | Recall@20 | Hit@20 | MRR@20 |
|---|---|---|---|
| Sparse (BM25) | 0.747 | 0.826 | 0.512 |
| Dense (BGE-M3) | 0.779 | 0.848 | 0.614 |
| Hybrid (BM25 + BGE-M3) | 0.784 | 0.855 | 0.627 |
| 2 giai đoạn (chưa fine-tune reranker) | 0.730 | 0.862 | 0.577 |
| **2 giai đoạn (reranker đã fine-tune)** | **0.831** | **0.901** | **0.675** |

### Chất lượng câu trả lời theo LLM

| Mô hình | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore-F1 |
|---|---|---|---|---|
| **Qwen2.5-7B-Instruct** (đang dùng) | **0.669** | **0.498** | **0.497** | **0.889** |
| Qwen3-8B | 0.634 | 0.487 | 0.481 | 0.889 |
| Llama-3.1-8B-Instruct | 0.601 | 0.456 | 0.458 | 0.885 |

### Đánh giá toàn hệ thống bằng RAGAS (đo trên Qwen2.5-7B-Instruct)

| Chỉ số | Giá trị |
|---|---|
| Faithfulness | 0.8416 |
| Context Recall | 0.8868 |

## Bộ dữ liệu

Hệ thống được xây dựng và đánh giá trên 2 bộ dữ liệu tự thu thập:

- **Kho văn bản pháp luật**: 1.150 văn bản (Luật, Nghị định, Thông tư, Nghị quyết, Quyết định...) thu thập từ [Thư viện Pháp luật](https://thuvienphapluat.vn), gồm 27.949 điều luật, được phân đoạn phân cấp (Phần → Chương → Mục → Điều → Khoản → Điểm) thành **86.373 chunks**, mỗi chunk kèm metadata đường dẫn phân cấp đầy đủ.
- **Bộ dữ liệu hỏi đáp**: 3.125 câu hỏi thực tế thu thập từ mục "Câu hỏi phổ biến" trên [Cổng dịch vụ công quốc gia](https://dichvucong.gov.vn), mỗi câu được ánh xạ tới điều khoản pháp lý tương ứng, chia theo tỉ lệ 7:1.5:1.5 (train:dev:test).

Chi tiết quy trình thu thập/tiền xử lý/thống kê dữ liệu: xem chương 3.1 khóa luận.

## Cấu trúc thư mục

```
Vietnamese-Legal-QA/
├── backend/
│   ├── src/
│   │   ├── app.py               # FastAPI: endpoint /chat/complete, /retrieval
│   │   ├── brain.py             # Router, query rewrite, generate answer, chitchat (OpenAI + Qwen)
│   │   ├── history.py           # Session (Redis) + lịch sử hội thoại (MongoDB)
│   │   ├── config.py            # Đọc toàn bộ cấu hình từ .env
│   │   └── utils.py             # Logging, sinh request_id
│   ├── search_document/
│   │   ├── combine_search.py    # Hợp nhất kết quả BGE + BM25 (fusion tuyến tính)
│   │   ├── search_with_bge.py   # Dense + sparse search qua BGE API + Qdrant (RRF)
│   │   ├── search_elastic.py    # BM25 search qua Elasticsearch + underthesea
│   │   └── reranking.py         # Gọi BGE reranker API (fine-tuned)
│   ├── requirements.txt
│   └── entrypoint.sh
├── chatbot-ui/
│   ├── chat_interface.py        # Giao diện chat Streamlit
│   ├── requirements.txt
│   └── entrypoint.sh
├── docker-compose.infra.yml     # Redis + MongoDB + Elasticsearch
├── index_es.py                  # Script index kho văn bản pháp luật vào Elasticsearch (chạy offline)
├── start_local.sh               # Script khởi động toàn bộ hệ thống (infra + backend + UI)
└── update_url.sh                # Cập nhật URL RunPod (vLLM) khi pod khởi động lại
```

## Cài đặt & chạy thử

### Yêu cầu

- Python 3.10+
- Docker & Docker Compose (cho Redis, MongoDB, Elasticsearch)
- Tài khoản OpenAI API (cho router/rewrite/fallback)
- Một trong hai: GPU riêng để tự host Qwen2.5-7B qua vLLM + BGE API server, hoặc thuê GPU cloud (khóa luận triển khai trên RunPod với RTX 3090 24GB)
- Tài khoản Qdrant Cloud (vector database)

### 1. Cấu hình biến môi trường

Tạo file `backend/.env` với các biến sau (tham khảo `backend/src/config.py`):

```env
# OpenAI — router / rewrite / fallback
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini

# Qwen2.5-7B qua vLLM (OpenAI-compatible)
LLM_BASE_URL=http://localhost:8000/v1
LLM_API_KEY=EMPTY
LLM_MODEL_NAME=Qwen/Qwen2.5-7B-Instruct
LLM_MAX_TOKENS=1024
LLM_TEMPERATURE=0.1

# BGE API server (embedding + reranking)
BGE_API_URL=http://localhost:8001

# Qdrant Cloud
QDRANT_URL=
QDRANT_API_KEY=
QDRANT_COLLECTION=law_bge_m3

# Elasticsearch
ES_HOST=http://localhost:9200
ES_INDEX=laws_bm25

# MongoDB / Redis
MONGO_URI=mongodb://localhost:27017/
MONGO_DB=final_project
MONGO_COLLECTION=history_chat
REDIS_HOST=localhost
REDIS_PORT=6379

# Retrieval
TOP_K_SEARCH=30
TOP_K_RERANK=5

# App
APP_HOST=127.0.0.1
APP_PORT=8002

# Bảo mật
# API_KEY: bắt buộc client gửi header X-API-Key. Để rỗng = không xác thực (chỉ dùng khi chạy loopback).
API_KEY=
# Bật Swagger UI (/docs, /redoc, /openapi.json) — nên tắt ở môi trường thật
ENABLE_DOCS=false
# Bật endpoint debug /retrieval — nên tắt ở môi trường thật
ENABLE_DEBUG_ENDPOINTS=false
# Giới hạn input
MAX_MESSAGE_LENGTH=2000
MAX_TOP_K_SEARCH=100
MAX_TOP_K_RERANK=20
```

> **Lưu ý bảo mật**: Redis/MongoDB/Elasticsearch trong `docker-compose.infra.yml` chạy không có xác thực nên chỉ được publish trên `127.0.0.1`. Nếu triển khai ra mạng, phải bật xác thực cho từng service, đặt `API_KEY` cho backend và đặt backend/UI sau reverse proxy có TLS.

### 2. Khởi động hạ tầng dữ liệu

```bash
docker compose -f docker-compose.infra.yml up -d
```

### 3. Index kho văn bản pháp luật vào Elasticsearch

```bash
python index_es.py   # chỉnh CHUNKS_PATH trỏ tới file dữ liệu chunk trước khi chạy
```

### 4. Chạy Backend API

```bash
cd backend
pip install -r requirements.txt --break-system-packages
PYTHONPATH=. python src/app.py
# API sẵn sàng tại http://localhost:8002 (docs: /docs — cần ENABLE_DOCS=true)
```

### 5. Chạy Chatbot UI

```bash
cd chatbot-ui
pip install -r requirements.txt --break-system-packages
# Nếu backend đã đặt API_KEY thì truyền cùng giá trị qua BACKEND_API_KEY
BACKEND_URL=http://localhost:8002 BACKEND_API_KEY= \
    streamlit run chat_interface.py --server.port 8501 --server.address 127.0.0.1
```

> Nếu dùng GPU cloud (RunPod) cho Qwen/BGE, có thể dùng script tổng `./start_local.sh` — script sẽ hỏi URL proxy hiện tại của pod, cập nhật `.env`, rồi khởi động lần lượt hạ tầng → backend → UI.

## API

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/` | Health check |
| `POST` | `/retrieval` | Chạy hybrid search + rerank, không qua LLM — dùng để debug/đánh giá riêng module truy xuất (chỉ bật khi `ENABLE_DEBUG_ENDPOINTS=true`) |
| `POST` | `/chat/complete` | Endpoint chính: định tuyến → (rewrite → truy xuất → rerank → sinh câu trả lời) hoặc chitchat, trả về `{role, content, sources}` |

Ví dụ gọi `/chat/complete`:

```bash
curl -X POST http://localhost:8002/chat/complete \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"bot_id": "bot_Legal_VN", "user_id": "demo-user", "message": "Thủ tục đăng ký kết hôn cần giấy tờ gì?"}'
```

## Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| LLM sinh câu trả lời | Qwen2.5-7B-Instruct, phục vụ qua vLLM |
| LLM phụ trợ | OpenAI GPT-4o-mini (router, rewrite, fallback) |
| Dense embedding | BAAI/BGE-M3 (1024 chiều) |
| Reranker | bge-reranker-v2-m3, fine-tuned bằng hard negative mining |
| Vector database | Qdrant Cloud |
| Full-text search | Elasticsearch 8.13 + `underthesea` (tách từ tiếng Việt) |
| Session store | Redis |
| Lưu lịch sử hội thoại | MongoDB |
| Hạ tầng GPU | RunPod (NVIDIA RTX 3090, 24GB VRAM) |

---
