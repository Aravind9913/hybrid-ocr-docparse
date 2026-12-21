"""Line-preserving text chunking and local CPU multilingual embeddings (reserves VRAM for GOT-OCR)."""

import re

from sentence_transformers import SentenceTransformer

from app.config import get_settings

_EMBEDDER: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    """Lazy-load the multilingual embedding model on CPU so 4GB RTX VRAM stays free for GOT-OCR."""
    global _EMBEDDER
    if _EMBEDDER is None:
        settings = get_settings()
        _EMBEDDER = SentenceTransformer(settings.EMBEDDING_MODEL, device="cpu")
    return _EMBEDDER


def _is_e5_model() -> bool:
    return "e5" in get_settings().EMBEDDING_MODEL.lower()


def embed_passage(text: str) -> list[float]:
    """Generate an embedding vector for a document passage or summary."""
    cleaned = text.strip() or "empty"
    if _is_e5_model():
        cleaned = f"passage: {cleaned}"
    vec = get_embedder().encode(cleaned, normalize_embeddings=True)
    return vec.tolist()


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Batch-embed document chunks for speed on large 500-page PDFs."""
    if not texts:
        return []
    use_e5 = _is_e5_model()
    prepared = [
        f"passage: {t.strip() or 'empty'}" if use_e5 else (t.strip() or "empty")
        for t in texts
    ]
    vecs = get_embedder().encode(prepared, batch_size=32, normalize_embeddings=True)
    return [v.tolist() for v in vecs]


def embed_query(query: str) -> list[float]:
    """Generate an embedding vector for a user search query."""
    cleaned = query.strip()
    if _is_e5_model():
        cleaned = f"query: {cleaned}"
    vec = get_embedder().encode(cleaned, normalize_embeddings=True)
    return vec.tolist()


def chunk_page_text(text: str, max_chars: int = 1600, overlap: int = 200) -> list[str]:
    """Split long page text along line boundaries into overlapping chunks while preserving newlines and tables."""
    raw_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in raw_lines if ln]
    cleaned = "\n".join(lines).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    cur_lines: list[str] = []
    cur_len = 0

    def _flush() -> None:
        if cur_lines:
            chunks.append("\n".join(cur_lines))

    for ln in lines:
        if len(ln) > max_chars:
            # Extremely long single line: flush current buffer, split cleanly on word boundaries
            _flush()
            cur_lines = []
            cur_len = 0
            start = 0
            step = max(120, max_chars - overlap)
            while start < len(ln):
                end = min(len(ln), start + max_chars)
                if end < len(ln):
                    ws = ln.rfind(" ", start + 40, end)
                    if ws > start:
                        end = ws
                chunks.append(ln[start:end].strip())
                if end >= len(ln):
                    break
                start = max(start + 1, end - overlap)
            continue

        add_len = len(ln) + (1 if cur_lines else 0)
        if cur_lines and (cur_len + add_len) > max_chars:
            _flush()
            # Carry over trailing complete lines fitting inside overlap budget
            tail_lines: list[str] = []
            tail_len = 0
            for prev_ln in reversed(cur_lines):
                need = len(prev_ln) + (1 if tail_lines else 0)
                if tail_len + need > overlap:
                    break
                tail_lines.insert(0, prev_ln)
                tail_len += need
            cur_lines = tail_lines
            cur_len = sum(len(x) for x in cur_lines) + max(0, len(cur_lines) - 1)

        cur_lines.append(ln)
        cur_len += len(ln) + (1 if len(cur_lines) > 1 else 0)

    _flush()
    return chunks


def reassemble_page_chunks(chunks: list[str]) -> str:
    """Stitch ordered chunks of one page back into single text with zero duplicated overlap."""
    non_empty = [c for c in chunks if c and c.strip()]
    if not non_empty:
        return ""
    if len(non_empty) == 1:
        return non_empty[0].strip()

    merged = non_empty[0].strip()
    for nxt_raw in non_empty[1:]:
        nxt = nxt_raw.strip()
        if not nxt:
            continue
        if nxt in merged:
            continue
        # Find longest suffix of merged matching prefix of nxt
        max_k = min(len(merged), len(nxt))
        overlap_len = 0
        for k in range(max_k, 0, -1):
            if merged.endswith(nxt[:k]):
                overlap_len = k
                break
        if overlap_len > 0:
            merged = merged + nxt[overlap_len:]
        else:
            # Try line-level overlap if leading whitespace differed
            m_lines = merged.splitlines()
            n_lines = nxt.splitlines()
            line_ov = 0
            max_lk = min(len(m_lines), len(n_lines))
            for lk in range(max_lk, 0, -1):
                if m_lines[-lk:] == n_lines[:lk]:
                    line_ov = lk
                    break
            if line_ov > 0:
                merged = "\n".join(m_lines + n_lines[line_ov:])
            else:
                merged = merged + "\n" + nxt
    return merged.strip()
