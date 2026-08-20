import json
import sys
from tqdm import tqdm
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk
from underthesea import word_tokenize
from multiprocessing import cpu_count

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
    if not text:
        return ""
    return word_tokenize(text.lower(), format="text")

def build_doc(item):
    path_string = item.get("path_string", "")
    content = item.get("content", "")
    chunk_id = item.get("chunk_id", "")
    search_text = f"{path_string} {content}"
    return {
        "_index": INDEX_NAME,
        "_id": chunk_id,
        "_source": {
            "search_text": preprocess(search_text),
            "law_title":   preprocess(item.get("law_title", "")),
            "path_string": preprocess(path_string),
            "content":     preprocess(content),
            "law_id":      item.get("law_id", ""),
            "chunk_id":    chunk_id,
            "url":         item.get("url", ""),
        }
    }

# LOAD DATA
print("Loading data...")
try:
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
except FileNotFoundError as e:
    raise SystemExit(f"CHUNKS_PATH does not exist: {CHUNKS_PATH}") from e
except json.JSONDecodeError as e:
    raise SystemExit(f"CHUNKS_PATH contains invalid JSON: {CHUNKS_PATH} ({e})") from e
if not isinstance(chunks, list):
    raise SystemExit(f"CHUNKS_PATH must contain a JSON list: {CHUNKS_PATH}")
print(f"Loaded {len(chunks):,} chunks")

# INDEXING với batch nhỏ + progress bar
BATCH_SIZE = 32
print(f"Indexing with {cpu_count()} CPUs...")

total_failed = 0
total_indexed = 0
for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc="Indexing"):
    batch = chunks[i:i + BATCH_SIZE]
    actions = [build_doc(item) for item in batch]
    indexed, failed = bulk(es, actions, raise_on_error=False)
    total_indexed += indexed
    failed_count = failed if isinstance(failed, int) else len(failed)
    if failed_count:
        print(f"Batch {i // BATCH_SIZE + 1}: {failed_count} documents failed")
    total_failed += failed_count

print(f"Done! Indexed {total_indexed:,} documents; {total_failed:,} failed")
if total_failed:
    sys.exit(1)
