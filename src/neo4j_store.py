from neo4j import GraphDatabase
from src.text_utils import query_terms, expanded_query_terms


class Neo4jStore:
    def __init__(self, uri, user, password):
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
            s.run("MERGE (d:Document {source:$source}) SET d.name=$name",
                  source=source, name=source)

    def upsert_chunk(self, chunk_id: str, source: str, text: str, index: int):
        with self.driver.session() as s:
            s.run("""
                MERGE (d:Document {source:$source})
                MERGE (c:Chunk {id:$chunk_id})
                SET c.text=$text, c.index=$index, c.source=$source
                MERGE (d)-[:HAS_CHUNK]->(c)
            """, source=source, chunk_id=chunk_id, text=text, index=index)

    def upsert_entity(self, name: str, etype: str = "Entity"):
        with self.driver.session() as s:
            s.run("MERGE (e:Entity {name:$name}) SET e.type=$etype", name=name, etype=etype)

    def link_mention(self, chunk_id: str, entity: str):
        with self.driver.session() as s:
            s.run("""
                MATCH (c:Chunk {id:$chunk_id})
                MATCH (e:Entity {name:$entity})
                MERGE (c)-[:MENTIONS]->(e)
            """, chunk_id=chunk_id, entity=entity)

    def link_relation(self, source: str, target: str, rel: str):
        rel = (rel or "RELATED_TO").upper().replace(" ", "_")
        rel = "".join(ch for ch in rel if ch.isalnum() or ch == "_")[:40] or "RELATED_TO"
        with self.driver.session() as s:
            s.run(f"""
                MATCH (a:Entity {{name:$source}})
                MATCH (b:Entity {{name:$target}})
                MERGE (a)-[r:{rel}]->(b)
            """, source=source, target=target)

    def stats(self):
        with self.driver.session() as s:
            q = lambda c: s.run(c).single()["c"]
            return {
                "documents": q("MATCH (d:Document) RETURN count(d) AS c"),
                "chunks": q("MATCH (c:Chunk) RETURN count(c) AS c"),
                "entities": q("MATCH (e:Entity) RETURN count(e) AS c"),
                "relationships": q("MATCH ()-[r]->() RETURN count(r) AS c"),
            }

    def search(self, query: str, limit: int = 3):
        base_terms = query_terms(query)
        terms = expanded_query_terms(query)
        if not terms:
            return []
        with self.driver.session() as s:
            # 1) score chunks by query term overlap + mentioned entities
            result = s.run("""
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
            """, terms=terms, limit=max(limit, 5))
            rows = [dict(r) for r in result]
            seen = {r["chunk_id"] for r in rows}

            # 2) graph expansion: follow entity relationships to related chunks
            exp = s.run("""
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
            """, terms=terms)

            for r in exp:
                d = dict(r)
                if d["chunk_id"] in seen:
                    continue
                text_l = (d.get("text") or "").lower()
                ents = [str(e).lower() for e in (d.get("entities") or [])]
                score = 1  # graph-connection bonus
                for t in terms:
                    if t in text_l:
                        score += 2
                    if any(t in n for n in ents):
                        score += 2
                # extra boost for direct base-term entity hits
                for t in base_terms:
                    if any(t in n for n in ents):
                        score += 1
                if score > 1:
                    d["score"] = score
                    rows.append(d)
                    seen.add(d["chunk_id"])

        rows.sort(key=lambda x: (x.get("score", 0), len(x.get("entities") or [])), reverse=True)
        return rows[:limit]
