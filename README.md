```
src/
├── app.py          ← entry point + toàn bộ pipeline trong 1 file
├── brain.py        ← OpenAI (route/rewrite) + Qwen (generate)
├── history.py      ← MongoDB lưu history + Redis session key
├── config.py       ← tất cả config
├── utils.py
└── search_document/
    ├── combine_search.py   ← BGE + BM25
    ├── search_with_bge.py  ← Qdrant Cloud
    ├── search_elastic.py   ← Elasticsearch
    └── reranking.py        ← BGE reranker finetuned
```