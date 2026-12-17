def retrieve(store, query: str, top_k: int = 3):
    return store.search(query=query, limit=top_k)
