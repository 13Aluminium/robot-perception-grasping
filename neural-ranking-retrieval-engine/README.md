# neural-ranking-retrieval-engine

Full retrieval and ranking system with synthetic interaction generation, neural two-tower ranking, FAISS ANN indexing, and offline/A-B evaluation.

## Architecture
Data Pipeline -> Feature Engineering -> Two-Tower Ranker -> Item Embeddings -> FAISS Index -> FastAPI Serving -> Evaluation

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
python src/data_pipeline.py --rows 1000000 --output data/interactions.csv
python src/feature_engineering.py --input data/interactions.csv --output data/features.parquet
python src/train_ranker.py --config configs/model.yaml
python src/build_index.py --config configs/index.yaml
uvicorn src.serve:app --reload
```

## Benchmark Results
Sample experiments show that larger embedding dimensions improve NDCG@10 modestly while increasing latency; IVF indices lower latency at some recall cost compared with exact search.
