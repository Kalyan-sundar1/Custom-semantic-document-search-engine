"""
Semantic Document Search API
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
import os
import time

from app.indexer import DocumentIndex


# App + index bootstrap

DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", "documents")

app = FastAPI(
    title="Semantic Document Search",
    description="Custom TF-IDF + Cosine Similarity search engine — no ML libraries.",
    version="1.0.0",
)

index = DocumentIndex(DOCUMENTS_DIR)


@app.on_event("startup")
def _startup():
    t0 = time.perf_counter()
    try:
        n = index.build()
        elapsed = time.perf_counter() - t0
        print(f"[INFO] Indexed {n} documents in {elapsed:.3f}s")
    except FileNotFoundError as exc:
        print(f"[WARN] {exc} — index will be empty until /index is called.")


# ---------------------------------------------------------------------------
# /search
# ---------------------------------------------------------------------------
@app.get("/search", summary="Search documents by query")
def search(
    q: str = Query(..., description="Search query string"),
    top_k: int = Query(3, ge=1, le=20, description="Number of results to return"),
):
    """
    Returns the top-k most relevant documents for the given query.

    - **q**: any natural-language search string
    - **top_k**: how many results to return (default 3, max 20)
    """
    if not index.is_built:
        raise HTTPException(status_code=503, detail="Index not ready. Call /index first.")

    if not q.strip():
        raise HTTPException(status_code=400, detail="Query parameter 'q' must not be empty.")

    results = index.search(q, top_k=top_k)

    return JSONResponse(
        content={
            "query": q,
            "total_documents": index.doc_count,
            "results": results,
        }
    )


# ---------------------------------------------------------------------------
# /index  (bonus endpoint)

@app.get("/index", summary="Rebuild the document index")
def rebuild_index():
    """
    Rescans the documents/ folder and rebuilds the TF-IDF index.
    Use this after adding or removing files.
    """
    t0 = time.perf_counter()
    try:
        n = index.build()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    elapsed = round(time.perf_counter() - t0, 3)
    return JSONResponse(
        content={
            "status": "ok",
            "documents_indexed": n,
            "elapsed_seconds": elapsed,
        }
    )



# /health

@app.get("/health", summary="Health check")
def health():
    return {"status": "ok", "indexed": index.is_built, "doc_count": index.doc_count}



# / — minimal HTML UI

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def ui():
    return HTMLResponse(content=_HTML_UI)


_HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Semantic Document Search</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: system-ui, -apple-system, sans-serif;
      background: #0f172a;
      color: #e2e8f0;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 3rem 1rem;
    }
    h1 { font-size: 2rem; font-weight: 700; color: #38bdf8; margin-bottom: .5rem; }
    p.sub { color: #94a3b8; margin-bottom: 2rem; font-size: .95rem; }
    .search-bar {
      display: flex; gap: .5rem; width: 100%; max-width: 700px;
      margin-bottom: 2rem;
    }
    input {
      flex: 1; padding: .75rem 1rem; border-radius: 8px; border: 1px solid #334155;
      background: #1e293b; color: #e2e8f0; font-size: 1rem; outline: none;
    }
    input:focus { border-color: #38bdf8; }
    button {
      padding: .75rem 1.4rem; border-radius: 8px; border: none;
      background: #0ea5e9; color: #fff; font-size: 1rem; cursor: pointer;
      font-weight: 600; transition: background .2s;
    }
    button:hover { background: #38bdf8; }
    .results { width: 100%; max-width: 700px; display: flex; flex-direction: column; gap: 1rem; }
    .card {
      background: #1e293b; border: 1px solid #334155; border-radius: 10px;
      padding: 1.2rem 1.4rem;
    }
    .card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: .5rem; }
    .doc-name { font-size: 1rem; font-weight: 600; color: #38bdf8; }
    .score {
      font-size: .85rem; font-weight: 700; padding: .25rem .6rem;
      border-radius: 20px; background: #0c4a6e; color: #7dd3fc;
    }
    .snippet { font-size: .9rem; color: #94a3b8; line-height: 1.5; }
    .rank { font-size: .8rem; color: #475569; margin-bottom: .25rem; }
    #status { color: #f87171; margin-bottom: 1rem; font-size: .9rem; }
    .empty { color: #64748b; font-style: italic; }
  </style>
</head>
<body>
  <h1>🔍 Semantic Document Search</h1>
  <p class="sub">Custom TF-IDF · Cosine Similarity · No ML libraries</p>

  <div class="search-bar">
    <input id="q" type="text" placeholder="e.g. artificial intelligence in finance" />
    <button onclick="doSearch()">Search</button>
  </div>

  <div id="status"></div>
  <div class="results" id="results"></div>

  <script>
    document.getElementById('q').addEventListener('keydown', e => {
      if (e.key === 'Enter') doSearch();
    });

    async function doSearch() {
      const q = document.getElementById('q').value.trim();
      const status = document.getElementById('status');
      const results = document.getElementById('results');
      status.textContent = '';
      results.innerHTML = '';

      if (!q) { status.textContent = 'Please enter a query.'; return; }

      status.textContent = 'Searching…';
      try {
        const res = await fetch('/search?q=' + encodeURIComponent(q) + '&top_k=3');
        const data = await res.json();
        status.textContent = '';

        if (!data.results || data.results.length === 0) {
          results.innerHTML = '<p class="empty">No relevant documents found.</p>';
          return;
        }

        data.results.forEach((r, i) => {
          results.innerHTML += `
            <div class="card">
              <div class="rank">#${i + 1}</div>
              <div class="card-header">
                <span class="doc-name">${r.document}</span>
                <span class="score">Score: ${r.score.toFixed(4)}</span>
              </div>
              <p class="snippet">${r.snippet}</p>
            </div>`;
        });
      } catch (err) {
        status.textContent = 'Error: ' + err.message;
      }
    }
  </script>
</body>
</html>
"""
