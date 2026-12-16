from pathlib import Path


def load_text_files(folder: str) -> list[dict]:
    """Load all .txt files from a folder."""
    folder_path = Path(folder)
    docs = []
    for p in sorted(folder_path.glob("*.txt")):
        text = p.read_text(encoding="utf-8").strip()
        if text:
            docs.append({"source": p.name, "path": str(p), "text": text})
    return docs


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks on word boundaries."""
    text = " ".join(text.split())
    if not text:
        return []

    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + 100:
                end = space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break

        next_start = max(0, end - overlap)
        if 0 < next_start < len(text) and text[next_start] != " ":
            space = text.find(" ", next_start)
            next_start = (space + 1) if space != -1 else end
        if next_start <= start:
            next_start = end
        start = next_start

    # remove duplicates while preserving order
    seen, out = set(), []
    for c in chunks:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out
