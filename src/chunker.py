from pathlib import Path


def load_text_files(path: str) -> list[dict]:
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.glob("*.txt"))
    docs = []
    for f in files:
        text = f.read_text(encoding="utf-8").strip()
        if text:
            docs.append({"source": f.name, "path": str(f), "text": text})
    return docs


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + 120:
                end = space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        next_start = max(0, end - overlap)
        if 0 < next_start < len(text) and text[next_start] != " ":
            sp = text.find(" ", next_start)
            next_start = (sp + 1) if sp != -1 else end
        if next_start <= start:
            next_start = end
        start = next_start
    seen, out = set(), []
    for c in chunks:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out
