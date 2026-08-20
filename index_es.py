import os
import sys

# Cho phép script standalone dùng tiện ích chung trong backend/src.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend", "src"))

import json
from tqdm import tqdm
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk
from multiprocessing import Pool, cpu_count
from text_utils import preprocess_vietnamese

# CONFIG
ES_URL      = "http://127.0.0.1:9200"
INDEX_NAME  = "laws_bm25"
CHUNKS_PATH = "/home/minhanh/legal-qa/data/all_laws_hierarchy_chunks.json"

# CONNECT
es = Elasticsearch(ES_URL)
print("Connected:", es.info()["version"]["number"])

# CREATE INDEX
if es.indices.exists(index=INDEX_NAME):
    print("Deleting existing index...")
    es.indices.delete(index=INDEX_NAME)

es.indices.create(
    index=INDEX_NAME,
    body={
        "settings": {
            "analysis": {
                "analyzer": {"default": {"type": "standard"}}
            }
        },
        "mappings": {
            "properties": {
                "search_text": {"type": "text"},
                "law_title":   {"type": "text"},
                "path_string": {"type": "text"},
                "content":     {"type": "text"},
                "law_id":      {"type": "keyword"},
                "chunk_id":    {"type": "keyword"},
                "url":         {"type": "keyword"},
            }
        }
    }
)
print("Index created!")

# PREPROCESS
def preprocess(text):
    return preprocess_vietnamese(text)

def build_doc(item):
    search_text = f"{item['path_string']} {item['content']}"
    return {
        "_index": INDEX_NAME,
        "_id": item["chunk_id"],
        "_source": {
            "search_text": preprocess(search_text),
            "law_title":   preprocess(item["law_title"]),
            "path_string": preprocess(item["path_string"]),
            "content":     preprocess(item["content"]),
            "law_id":      item["law_id"],
            "chunk_id":    item["chunk_id"],
            "url":         item.get("url", ""),
        }
    }

# LOAD DATA
print("Loading data...")
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)
print(f"Loaded {len(chunks):,} chunks")

# INDEXING với batch nhỏ + progress bar
BATCH_SIZE = 32
print(f"Indexing with {cpu_count()} CPUs...")

for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc="Indexing"):
    batch = chunks[i:i + BATCH_SIZE]
    actions = [build_doc(item) for item in batch]
    bulk(es, actions)

print(f"Done! Indexed {len(chunks):,} documents")
