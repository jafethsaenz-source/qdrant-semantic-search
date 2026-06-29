# Qdrant Semantic Search Demo

A simple semantic search engine built with:

- Python
- Qdrant Vector Database
- Sentence Transformers
- all-MiniLM-L6-v2 embeddings

## Features

- Store support articles in Qdrant
- Generate embeddings automatically
- Semantic search using natural language
- Interactive command line interface

## Project Structure

```text
data/
src/
requirements.txt
README.md
```

## Installation

```bash
git clone <repository>
cd qdrant-semantic-search

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file:

```env
QDRANT_URL=your_cluster_url
QDRANT_API_KEY=your_api_key
```

## Run the project

Load articles:

```bash
python src/load_articles.py
```

Start semantic search:

```bash
python src/search.py
```
