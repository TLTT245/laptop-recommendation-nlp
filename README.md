# Laptop Recommendation from Vietnamese Queries

Takes a free-text request in Vietnamese (budget, RAM, use case and so on) and returns ranked laptops with reasons.

Pipeline (`recommender.py`): text preprocessing, entity and intent extraction, rule-based reasoning, sentence embeddings, FAISS search, hybrid ranking, explanation.

| File | Purpose |
|---|---|
| `gradio_app.py` | Web demo |
| `compare_search_methods.py` | Semantic, TF-IDF and hybrid search side by side |
| `ranking_metrics.py` | Precision@K, Recall@K and other ranking metrics |
| `phobert_ner/generate_ner_dataset.py` | Generate synthetic NER training data |
| `phobert_ner/train_phobert_ner.py` | Train PhoBERT for NER |
| `crawler/crawl_fptshop.py` | Product page crawler |
| `data/synonym_map.json`, `ner/ner_entities.json` | Synonyms and entity lists |

## Usage

```bash
pip install -r requirements.txt
# put the product table at data/dataset.xlsx
python gradio_app.py
```

Product data was collected from retailer websites and is not included.

## Author

**Trần Lê Trường Thịnh** ([@TLTT245](https://github.com/TLTT245))
