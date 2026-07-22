# DocuMind (lean) — Hybrid RAG with LangChain

A small, hybrid-retrieval RAG project built around one chain pattern:

```
(dense + BM25 → EnsembleRetriever) | format_docs | prompt_template | llm | StrOutputParser
```

Dense (sentence-transformers embeddings + Qdrant) and BM25 (exact-token lexical search) are fused via LangChain's `EnsembleRetriever` — its native Reciprocal Rank Fusion. **No reranking stage** — this is "hybrid RAG only," not "hybrid + rerank," kept deliberately simple. See `rag_chain/retrieval.py` and `rag_chain/chain.py`.

## ⚠️ Version pinning matters here

LangChain shipped a **v1.x major release** that restructured `langchain.retrievers` (where `EnsembleRetriever` lives) and bumped `langchain-core` to `>=1.0`. Installing `langchain`/`langchain-core` unpinned will pull in the new major version and break the imports in this project. `requirements.txt` pins to the last verified-compatible `0.3.x` set:

```
langchain==0.3.27
langchain-core==0.3.86
langchain-community==0.3.27
langchain-text-splitters==0.3.11
langchain-qdrant<1.0
langchain-groq<1.0
```

If you want to move to LangChain v1.x later, `EnsembleRetriever` still exists there — just under a different import path — worth checking their migration guide before bumping.

## The stack

| Stage | Component | File |
|---|---|---|
| Loader | `PyPDFLoader` / `Docx2txtLoader` / `TextLoader` | `rag_chain/ingest.py` |
| Splitter | `RecursiveCharacterTextSplitter` | `rag_chain/ingest.py` |
| Embeddings | `HuggingFaceBgeEmbeddings` (real sentence-transformers model) | `rag_chain/store.py` |
| Vector DB | `QdrantVectorStore`, embedded/local — no Docker | `rag_chain/store.py` |
| Lexical | `BM25Retriever` | `rag_chain/retrieval.py` |
| Fusion | `EnsembleRetriever` (native RRF) | `rag_chain/retrieval.py` |
| Generation | `ChatPromptTemplate` → `ChatGroq` → `StrOutputParser` | `rag_chain/chain.py` |

## Why `HuggingFaceBgeEmbeddings` specifically

BGE models are asymmetric — queries want an instruction prefix, passages don't. `HuggingFaceBgeEmbeddings` (from `langchain_community`) is the LangChain class that actually exposes a `query_instruction` field for this. The newer `langchain_huggingface.HuggingFaceEmbeddings` class does **not** have that field — it's a strict pydantic model (`extra="forbid"`) that would raise a validation error if you tried. Verified directly against both installed classes before writing this.

## Why hybrid, and why no reranker

- **Dense** (sentence-transformer cosine similarity) catches semantic/paraphrase matches.
- **BM25** catches exact tokens dense embeddings are comparatively weak at — error codes, SKUs, IDs.
- **`EnsembleRetriever`** fuses both by *rank position* (Reciprocal Rank Fusion), not raw score — cosine similarity and BM25 scores live on incompatible scales, so RRF sidesteps needing to reconcile them.
- No cross-encoder reranking stage on top — that's the accuracy/latency trade this version makes to stay simple. Add `ContextualCompressionRetriever` + `CrossEncoderReranker` wrapping the ensemble retriever if you want that precision pass back.

## The chain itself

```python
retriever = get_hybrid_retriever(k=4)       # dense + BM25 -> EnsembleRetriever
prompt = ChatPromptTemplate.from_template(_TEMPLATE)
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

- `retriever | format_docs` — the fused, ranked `Document` list gets piped straight into `format_docs`, which joins their text into one context block.
- `RunnablePassthrough()` — passes the raw question straight through unchanged into the prompt's `{question}` slot.
- `StrOutputParser()` — unwraps the LLM's message object into a plain string (and streams cleanly, chunk by chunk).

## Keeping loading fast despite going back to sentence-transformers

Real sentence-transformers models are slower to cold-start than the fastembed/ONNX alternative — that's the honest trade-off of using an actual HuggingFace/sentence-transformers embedding model as requested here. Two things still keep re-runs fast:

- **`data/ingested.json` registry** — a file's content hash is checked *before* loading or embedding it at all; already-indexed files are skipped entirely on re-upload or app restart.
- **`@lru_cache` on `get_embeddings()`/`get_vectorstore()`** — the model loads once per process, not once per Streamlit rerun.
- **BM25 rebuilds lazily**, only when `retrieval.invalidate()` has actually been called (after an ingest/delete) — not on every question asked.

If cold-start time still matters more than accuracy for your use case, `BAAI/bge-small-en-v1.5` (the current default in `config.py`) is already the smaller end of BGE models; `sentence-transformers/all-MiniLM-L6-v2` is even smaller if you want to trade further.

## Trade-offs versus the fuller version

- **No reranking stage** — hybrid retrieval only, as requested. Add `CrossEncoderReranker` back in if you need the extra precision pass.
- **No citation markers in the answer** — sources are shown separately (doc name + page) below the answer, not parsed out of the model's response.
- **No LLM fallback chain** — a single `ChatGroq` call. Add `.with_retry().with_fallbacks([...])` back in `chain.py`'s `get_llm()` for resilience against rate limits.
- **In-memory BM25, rebuilt from Qdrant's payloads** — fine at this project's scale; a persistent sparse index is the scale-up path for a much larger corpus.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add GROQ_API_KEY
streamlit run app.py
```
