from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

from src.text_utils import query_terms, expanded_terms


class BaseGraphStore:
    def close(self):
        pass

    def verify(self):
        pass

    def clear(self):
        raise NotImplementedError

    def upsert_document(self, source: str):
        raise NotImplementedError

    def upsert_chunk(self, chunk_id: str, source: str, text: str, index: int):
        raise NotImplementedError

    def upsert_entity(self, name: str, etype: str = "Entity"):
        raise NotImplementedError

    def link_mention(self, chunk_id: str, entity: str):
        raise NotImplementedError

    def link_relation(self, source: str, target: str, rel: str):
        raise NotImplementedError

    def stats(self) -> dict:
        raise NotImplementedError

    def search(self, query: str, limit: int = 3) -> list[dict]:
        raise NotImplementedError


class Neo4jStore(BaseGraphStore):
    def __init__(self, uri, user, password):
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def verify(self):
        self.driver.verify_connectivity()

    def clear(self):
        with self.driver.session() as s:
            s.run("MATCH (n) DETACH DELETE n")

    def upsert_document(self, source: str):
        with self.driver.session() as s:
            s.run("MERGE (d:Document {source:$source}) SET d.name=$name", source=source, name=source)

    def upsert_chunk(self, chunk_id: str, source: str, text: str, index: int):
        with self.driver.session() as s:
            s.run(
                """
                MERGE (d:Document {source:$source})
                MERGE (c:Chunk {id:$chunk_id})
                SET c.text=$text, c.index=$index, c.source=$source
                MERGE (d)-[:HAS_CHUNK]->(c)
                """,
                source=source,
                chunk_id=chunk_id,
                text=text,
                index=index,
            )

    def upsert_entity(self, name: str, etype: str = "Entity"):
        with self.driver.session() as s:
            s.run("MERGE (e:Entity {name:$name}) SET e.type=$etype", name=name, etype=etype)

    def link_mention(self, chunk_id: str, entity: str):
        with self.driver.session() as s:
            s.run(
                """
                MATCH (c:Chunk {id:$chunk_id})
                MATCH (e:Entity {name:$entity})
                MERGE (c)-[:MENTIONS]->(e)
                """,
                chunk_id=chunk_id,
                entity=entity,
            )

    def link_relation(self, source: str, target: str, rel: str):
        rel = (rel or "RELATED_TO").upper().replace(" ", "_")
        rel = "".join(ch for ch in rel if ch.isalnum() or ch == "_")[:40] or "RELATED_TO"
        with self.driver.session() as s:
            s.run(
                f"""
                MATCH (a:Entity {{name:$source}})
                MATCH (b:Entity {{name:$target}})
                MERGE (a)-[r:{rel}]->(b)
                """,
                source=source,
                target=target,
            )

    def stats(self) -> dict:
        with self.driver.session() as s:
            q = lambda c: s.run(c).single()["c"]
            return {
                "documents": q("MATCH (d:Document) RETURN count(d) AS c"),
                "chunks": q("MATCH (c:Chunk) RETURN count(c) AS c"),
                "entities": q("MATCH (e:Entity) RETURN count(e) AS c"),
                "relationships": q("MATCH ()-[r]->() RETURN count(r) AS c"),
            }

    def search(self, query: str, limit: int = 3) -> list[dict]:
        base = query_terms(query)
        terms = expanded_terms(query)
        if not terms:
            return []
        with self.driver.session() as s:
            result = s.run(
                """
                MATCH (c:Chunk)
                OPTIONAL MATCH (c)-[:MENTIONS]->(e:Entity)
                WITH c, collect(DISTINCT e.name) AS entities
                WITH c, entities,
                     reduce(score = 0, term IN $terms |
                        score + CASE WHEN toLower(c.text) CONTAINS term THEN 2 ELSE 0 END
                     ) AS text_score,
                     reduce(es = 0, term IN $terms |
                        es + size([n IN entities WHERE toLower(n) CONTAINS term | 1])
                     ) AS entity_score
                WITH c, entities, (text_score + (entity_score * 2)) AS score
                WHERE score > 0
                RETURN c.id AS chunk_id, c.text AS text, c.source AS source, score, entities
                ORDER BY score DESC
                LIMIT $limit
                """,
                terms=terms,
                limit=max(limit, 5),
            )
            rows = [dict(r) for r in result]
            seen = {r["chunk_id"] for r in rows}

            # Graph expansion: follow matched entities to neighboring entities/chunks.
            exp = s.run(
                """
                MATCH (e:Entity)
                WHERE any(term IN $terms WHERE toLower(e.name) CONTAINS term)
                OPTIONAL MATCH (e)-[]-(e2:Entity)<-[:MENTIONS]-(c:Chunk)
                OPTIONAL MATCH (e)<-[:MENTIONS]-(c2:Chunk)
                WITH collect(DISTINCT c) + collect(DISTINCT c2) AS chunks
                UNWIND chunks AS c
                WITH DISTINCT c
                WHERE c IS NOT NULL
                OPTIONAL MATCH (c)-[:MENTIONS]->(ent:Entity)
                RETURN c.id AS chunk_id, c.text AS text, c.source AS source, collect(DISTINCT ent.name) AS entities
                LIMIT 10
                """,
                terms=terms,
            )
            for r in exp:
                d = dict(r)
                if d["chunk_id"] in seen:
                    continue
                text_l = (d.get("text") or "").lower()
                ents = [str(e).lower() for e in (d.get("entities") or [])]
                score = 1
                for t in terms:
                    if t in text_l:
                        score += 2
                    if any(t in n for n in ents):
                        score += 2
                for t in base:
                    if any(t in n for n in ents):
                        score += 1
                if score > 1:
                    d["score"] = score
                    rows.append(d)
                    seen.add(d["chunk_id"])

        rows.sort(key=lambda x: (x.get("score", 0), len(x.get("entities") or [])), reverse=True)
        return rows[:limit]


@dataclass
class LocalGraphStore(BaseGraphStore):
    documents: dict[str, dict] = field(default_factory=dict)
    chunks: dict[str, dict] = field(default_factory=dict)
    entities: dict[str, dict] = field(default_factory=dict)
    mentions: set[tuple[str, str]] = field(default_factory=set)
    relations: set[tuple[str, str, str]] = field(default_factory=set)

    def clear(self):
        self.documents.clear()
        self.chunks.clear()
        self.entities.clear()
        self.mentions.clear()
        self.relations.clear()

    def upsert_document(self, source: str):
        self.documents[source] = {"source": source, "name": source}

    def upsert_chunk(self, chunk_id: str, source: str, text: str, index: int):
        self.upsert_document(source)
        self.chunks[chunk_id] = {"id": chunk_id, "source": source, "text": text, "index": index}

    def upsert_entity(self, name: str, etype: str = "Entity"):
        name = (name or "").strip().lower()
        if not name:
            return
        self.entities.setdefault(name, {"name": name, "type": etype})

    def link_mention(self, chunk_id: str, entity: str):
        entity = (entity or "").strip().lower()
        if chunk_id in self.chunks and entity:
            self.upsert_entity(entity)
            self.mentions.add((chunk_id, entity))

    def link_relation(self, source: str, target: str, rel: str):
        s = (source or "").strip().lower()
        t = (target or "").strip().lower()
        r = (rel or "RELATED_TO").strip().upper().replace(" ", "_") or "RELATED_TO"
        if s and t and s != t:
            self.upsert_entity(s)
            self.upsert_entity(t)
            self.relations.add((s, t, r))

    def stats(self) -> dict:
        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "entities": len(self.entities),
            "relationships": len(self.mentions) + len(self.relations),
        }

    def _chunk_entities(self, chunk_id: str) -> list[str]:
        return [e for c, e in self.mentions if c == chunk_id]

    def search(self, query: str, limit: int = 3) -> list[dict]:
        base = query_terms(query)
        terms = expanded_terms(query)
        if not terms:
            return []

        rows = []
        for chunk_id, chunk in self.chunks.items():
            text_l = chunk["text"].lower()
            entities = self._chunk_entities(chunk_id)
            ent_l = [e.lower() for e in entities]
            score = 0
            for t in terms:
                if t in text_l:
                    score += 2
                score += 2 * sum(1 for e in ent_l if t in e)
            if score > 0:
                rows.append({
                    "chunk_id": chunk_id,
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "score": float(score),
                    "entities": entities,
                })

        # graph expansion: matched entities -> related entities -> chunks mentioning them
        matched_entities = set()
        for t in terms:
            for e in self.entities:
                if t in e:
                    matched_entities.add(e)
        related_entities = set(matched_entities)
        for s, t, _ in self.relations:
            if s in matched_entities:
                related_entities.add(t)
            if t in matched_entities:
                related_entities.add(s)

        seen = {r["chunk_id"] for r in rows}
        for chunk_id, chunk in self.chunks.items():
            if chunk_id in seen:
                continue
            entities = self._chunk_entities(chunk_id)
            ent_l = [e.lower() for e in entities]
            overlap = len(related_entities.intersection(set(ent_l)))
            if overlap == 0:
                continue
            text_l = chunk["text"].lower()
            score = 1 + overlap
            for t in terms:
                if t in text_l:
                    score += 2
            for t in base:
                if any(t in e for e in ent_l):
                    score += 1
            rows.append({
                "chunk_id": chunk_id,
                "text": chunk["text"],
                "source": chunk["source"],
                "score": float(score),
                "entities": entities,
            })
            seen.add(chunk_id)

        rows.sort(key=lambda x: (x.get("score", 0), len(x.get("entities") or [])), reverse=True)
        return rows[:limit]
