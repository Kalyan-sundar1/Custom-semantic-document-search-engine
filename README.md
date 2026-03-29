# Semantic Document Search Engine

A custom semantic search engine built **from scratch** — no sklearn, Hugging Face, spaCy, gensim, or any external NLP/ML library. Text vectorization (TF-IDF) and similarity (Cosine) are fully hand-implemented using only Python's standard library and `math`.

---

## Project Structure

```
semantic-search/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI application & HTML UI
│   ├── indexer.py       # Document loader & search orchestrator
│   └── vectorizer.py    # Custom TF-IDF + Cosine Similarity
├── documents/           # Drop your .txt files here (50 samples included)
├── requirements.txt
└── README.md
```

---

## How It Works

### 1. Tokenization
- Lowercase → strip non-alpha characters (via `re`)
- Remove common English stop-words (built-in set, no NLTK)
- Lightweight suffix-stripping stemmer (no NLTK Porter stemmer)

### 2. TF-IDF Vectorization
- **TF** (Term Frequency) = `count(term, doc) / len(doc)`
- **IDF** (Inverse Document Frequency) = `log((N+1) / (df+1)) + 1` (smoothed)
- **TF-IDF weight** = `TF × IDF`
- Vectors are stored as sparse Python dicts `{term: weight}`

### 3. Cosine Similarity
- `cosine(A, B) = (A · B) / (|A| × |B|)`
- Dot product computed only over shared terms (efficient for sparse vectors)
- Fully implemented using `math.sqrt` — no numpy

---

## Setup

### Prerequisites
- Python 3.9+

### Install Dependencies

```bash
cd semantic-search
pip install -r requirements.txt
```

### Run the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The server starts, automatically indexes all `.txt` files in `documents/`, and is ready to serve requests.

---

## API Endpoints

### `GET /search?q=<query>`
Search for the top 3 most relevant documents.

| Parameter | Type   | Default | Description                        |
|-----------|--------|---------|------------------------------------|
| `q`       | string | —       | Search query (required)            |
| `top_k`   | int    | 3       | Number of results (max 20)         |

**Example Request:**
```
GET http://localhost:8000/search?q=artificial intelligence in finance
```

**Example Response:**
```json
{
  "query": "artificial intelligence in finance",
  "total_documents": 50,
  "results": [
    {
      "document": "doc_001_finance_ai_1.txt",
      "score": 0.8732,
      "snippet": "AI systems are transforming investment research by automating complex data analysis..."
    },
    {
      "document": "doc_004_finance_ai_4.txt",
      "score": 0.7415,
      "snippet": "Robo-advisors powered by artificial intelligence are democratizing wealth management..."
    },
    {
      "document": "doc_003_finance_ai_3.txt",
      "score": 0.6891,
      "snippet": "Risk assessment in banking has been improved significantly through deep learning..."
    }
  ]
}
```

---

### `GET /index`
Rebuild the document index. Use this after adding or removing `.txt` files from `documents/`.

**Example Request:**
```
GET http://localhost:8000/index
```

**Example Response:**
```json
{
  "status": "ok",
  "documents_indexed": 50,
  "elapsed_seconds": 0.143
}
```

---

### `GET /health`
Health check endpoint.

```json
{
  "status": "ok",
  "indexed": true,
  "doc_count": 50
}
```

---

### `GET /`
Opens a minimal HTML search UI in your browser. Type a query and see ranked results instantly.

---

## Sample API Calls (curl)

```bash
# Basic search
curl "http://localhost:8000/search?q=machine+learning+deep+learning"

# Return top 5 results
curl "http://localhost:8000/search?q=climate+change+renewable+energy&top_k=5"

# Rebuild index after adding new files
curl "http://localhost:8000/index"

# Health check
curl "http://localhost:8000/health"
```

---

## Adding Your Own Documents

1. Copy `.txt` files (300–500 words each) into the `documents/` folder.
2. Call `GET /index` to reprocess and rebuild the index.
3. Search immediately — no restart needed.

---

## Constraints Satisfied

| Requirement | Status |
|---|---|
| No sklearn / gensim / spaCy / Hugging Face | ✅ |
| Manual TF-IDF vectorization | ✅ |
| Manual Cosine Similarity | ✅ |
| Only `math`, `re`, standard library | ✅ |
| `/search?q=` endpoint | ✅ |
| Top 3 results with score + snippet | ✅ |
| Bonus `/index` endpoint | ✅ |
| Minimal HTML UI | ✅ |
