from neo4j import GraphDatabase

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
        terms = [t.lower() for t in query.replace("?", " ").replace(",", " ").replace(".", " ").split() if len(t) > 2]
        if not terms:
            return []
        with self.driver.session() as s:
            result = s.run("""
                MATCH (c:Chunk)
                WITH c, reduce(score = 0, term IN $terms |
                    score + CASE WHEN toLower(c.text) CONTAINS term THEN 1 ELSE 0 END
                ) AS text_score
                OPTIONAL MATCH (c)-[:MENTIONS]->(e:Entity)
                WITH c, text_score, collect(DISTINCT e.name) AS entities
                WITH c, text_score, entities,
                     reduce(es = 0, term IN $terms |
                        es + CASE WHEN any(n IN entities WHERE toLower(n) CONTAINS term) THEN 1 ELSE 0 END
                     ) AS entity_score
                WITH c, entities, (text_score + entity_score) AS score
                WHERE score > 0
                RETURN c.id AS chunk_id, c.text AS text, c.source AS source, score, entities
                ORDER BY score DESC
                LIMIT $limit
            """, terms=terms, limit=limit)
            return [dict(r) for r in result]
