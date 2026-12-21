"""
Semantic Memory - Structured facts: entities, relations, concepts (KG + vector)
Deduplication: entity resolution, canonicalization
Query: graph traversal, vector similarity, hybrid
"""

import sqlite3
import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Set, Tuple
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    SentenceTransformer = None

try:
    import simhash
    HAS_SIMHASH = True
except ImportError:
    HAS_SIMHASH = False


@dataclass
class Entity:
    """A semantic entity (concept, object, person, etc.)."""
    id: str
    canonical_name: str
    aliases: List[str] = field(default_factory=list)
    entity_type: str = "concept"  # concept, person, organization, location, event, etc.
    description: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    confidence: float = 1.0
    source: str = "user"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    access_count: int = 0
    last_accessed: float = field(default_factory=time.time)
    simhash: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['embedding'] = self.embedding
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Entity':
        return cls(**data)

    def get_all_names(self) -> List[str]:
        """Get canonical name and all aliases."""
        return [self.canonical_name] + self.aliases

    def matches_name(self, name: str, threshold: float = 0.8) -> bool:
        """Check if name matches this entity (for deduplication)."""
        name_lower = name.lower().strip()
        for n in self.get_all_names():
            if n.lower() == name_lower:
                return True
            # Simple fuzzy match
            if len(name_lower) > 3 and len(n) > 3:
                if name_lower in n.lower() or n.lower() in name_lower:
                    return True
        return False


@dataclass
class Relation:
    """A relation between two entities."""
    id: str
    subject_id: str
    predicate: str  # e.g., "is_a", "part_of", "located_in", "created_by"
    object_id: str
    properties: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    source: str = "user"
    created_at: float = field(default_factory=time.time)
    evidence: List[str] = field(default_factory=list)  # Supporting text snippets

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Relation':
        return cls(**data)


class SemanticMemory:
    """
    Semantic memory system for structured knowledge: entities, relations, concepts.
    Combines knowledge graph (SQLite) with vector embeddings for hybrid queries.
    """

    def __init__(
        self,
        db_path: str = "memory/semantic.db",
        embedding_model: str = "all-MiniLM-L6-v2",
        embedding_dim: int = 384,
        deduplication_threshold: float = 0.85,
        enable_simhash: bool = True
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = embedding_dim
        self.deduplication_threshold = deduplication_threshold
        self.enable_simhash = enable_simhash and HAS_SIMHASH

        # Initialize embedding model
        self.embedder = None
        if HAS_SENTENCE_TRANSFORMERS:
            self.embedder = SentenceTransformer(embedding_model)
            self.embedding_dim = self.embedder.get_sentence_embedding_dimension()

        self._init_db()

    def _init_db(self):
        """Initialize SQLite database with required tables."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS entities (
                    id TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    aliases TEXT NOT NULL DEFAULT '[]',
                    entity_type TEXT NOT NULL DEFAULT 'concept',
                    description TEXT NOT NULL DEFAULT '',
                    properties TEXT NOT NULL DEFAULT '{}',
                    embedding BLOB,
                    confidence REAL DEFAULT 1.0,
                    source TEXT NOT NULL DEFAULT 'user',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    access_count INTEGER DEFAULT 0,
                    last_accessed REAL NOT NULL,
                    simhash INTEGER
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(canonical_name)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_entities_confidence ON entities(confidence)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_entities_access ON entities(last_accessed)
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS relations (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object_id TEXT NOT NULL,
                    properties TEXT NOT NULL DEFAULT '{}',
                    confidence REAL DEFAULT 1.0,
                    source TEXT NOT NULL DEFAULT 'user',
                    created_at REAL NOT NULL,
                    evidence TEXT NOT NULL DEFAULT '[]',
                    FOREIGN KEY (subject_id) REFERENCES entities(id),
                    FOREIGN KEY (object_id) REFERENCES entities(id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_relations_subject ON relations(subject_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_relations_object ON relations(object_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_relations_predicate ON relations(predicate)
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS entity_mentions (
                    id TEXT PRIMARY KEY,
                    entity_id TEXT NOT NULL,
                    context TEXT NOT NULL,
                    source TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    FOREIGN KEY (entity_id) REFERENCES entities(id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_mentions_entity ON entity_mentions(entity_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_mentions_time ON entity_mentions(timestamp)
            """)

            conn.commit()

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        """Generate embedding for text."""
        if self.embedder is None:
            return None
        emb = self.embedder.encode(text, convert_to_numpy=True)
        return emb.tolist()

    def _serialize_embedding(self, embedding: List[float]) -> bytes:
        return np.array(embedding, dtype=np.float32).tobytes()

    def _deserialize_embedding(self, blob: bytes) -> List[float]:
        return np.frombuffer(blob, dtype=np.float32).tolist()

    def _compute_simhash(self, text: str) -> Optional[int]:
        """Compute simhash for deduplication."""
        if not self.enable_simhash:
            return None
        try:
            return simhash.Simhash(text).value
        except Exception:
            return None

    def _simhash_similarity(self, hash1: int, hash2: int) -> float:
        """Compute similarity from simhash values (0-1)."""
        if hash1 is None or hash2 is None:
            return 0.0
        # Hamming distance normalized to 0-1 (64-bit simhash)
        distance = bin(hash1 ^ hash2).count('1')
        return 1.0 - (distance / 64.0)

    def add_entity(
        self,
        canonical_name: str,
        entity_type: str = "concept",
        description: str = "",
        aliases: Optional[List[str]] = None,
        properties: Optional[Dict[str, Any]] = None,
        confidence: float = 1.0,
        source: str = "user",
        auto_deduplicate: bool = True
    ) -> Entity:
        """Add a new entity or merge with existing."""
        aliases = aliases or []
        properties = properties or {}

        # Check for existing similar entity
        if auto_deduplicate:
            existing = self.find_similar_entity(canonical_name, aliases)
            if existing:
                return self._merge_entity(existing, canonical_name, aliases, description, properties, confidence, source)

        entity_id = str(uuid.uuid4())
        now = time.time()
        text_for_embedding = f"{canonical_name}. {description}"
        embedding = self._get_embedding(text_for_embedding)
        embedding_blob = self._serialize_embedding(embedding) if embedding else None
        simhash_val = self._compute_simhash(text_for_embedding)

        entity = Entity(
            id=entity_id,
            canonical_name=canonical_name,
            aliases=aliases,
            entity_type=entity_type,
            description=description,
            properties=properties,
            embedding=embedding,
            confidence=confidence,
            source=source,
            created_at=now,
            updated_at=now,
            last_accessed=now,
            simhash=simhash_val
        )

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO entities (id, canonical_name, aliases, entity_type, description,
                                    properties, embedding, confidence, source, created_at,
                                    updated_at, last_accessed, simhash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                entity_id, canonical_name, json.dumps(aliases), entity_type, description,
                json.dumps(properties), embedding_blob, confidence, source, now, now, now, simhash_val
            ))
            conn.commit()

        return entity

    def find_similar_entity(
        self,
        name: str,
        aliases: Optional[List[str]] = None,
        threshold: Optional[float] = None
    ) -> Optional[Entity]:
        """Find existing entity similar to given name/aliases."""
        threshold = threshold or self.deduplication_threshold
        aliases = aliases or []
        all_names = [name] + aliases

        with sqlite3.connect(self.db_path) as conn:
            # First try exact name match
            placeholders = ','.join('?' * len(all_names))
            cursor = conn.execute(f"""
                SELECT * FROM entities WHERE canonical_name IN ({placeholders})
                OR aliases LIKE ?
            """, all_names + [f"%{name}%"])

            for row in cursor.fetchall():
                entity = self._row_to_entity(row)
                for n in all_names:
                    if entity.matches_name(n):
                        return entity

            # Then try simhash similarity
            if self.enable_simhash:
                name_hash = self._compute_simhash(name)
                if name_hash:
                    cursor = conn.execute("SELECT * FROM entities WHERE simhash IS NOT NULL")
                    for row in cursor.fetchall():
                        entity = self._row_to_entity(row)
                        if entity.simhash:
                            sim = self._simhash_similarity(name_hash, entity.simhash)
                            if sim >= threshold:
                                return entity

        return None

    def _merge_entity(
        self,
        existing: Entity,
        new_name: str,
        new_aliases: List[str],
        new_description: str,
        new_properties: Dict[str, Any],
        new_confidence: float,
        new_source: str
    ) -> Entity:
        """Merge new information into existing entity."""
        # Add new name as alias if not already present
        if new_name not in existing.get_all_names():
            existing.aliases.append(new_name)

        # Add new aliases
        for alias in new_aliases:
            if alias not in existing.get_all_names():
                existing.aliases.append(alias)

        # Merge description (keep longer/more detailed)
        if len(new_description) > len(existing.description):
            existing.description = new_description

        # Merge properties
        existing.properties.update(new_properties)

        # Update confidence (weighted average)
        existing.confidence = (existing.confidence + new_confidence) / 2

        # Update source if new source has higher confidence
        if new_confidence > existing.confidence:
            existing.source = new_source

        existing.updated_at = time.time()
        existing.last_accessed = time.time()

        # Recompute embedding
        text_for_embedding = f"{existing.canonical_name}. {existing.description}"
        embedding = self._get_embedding(text_for_embedding)
        existing.embedding = embedding
        embedding_blob = self._serialize_embedding(embedding) if embedding else None
        existing.simhash = self._compute_simhash(text_for_embedding)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE entities SET
                    aliases = ?, description = ?, properties = ?, embedding = ?,
                    confidence = ?, source = ?, updated_at = ?, last_accessed = ?, simhash = ?
                WHERE id = ?
            """, (
                json.dumps(existing.aliases), existing.description,
                json.dumps(existing.properties), embedding_blob,
                existing.confidence, existing.source, existing.updated_at,
                existing.last_accessed, existing.simhash, existing.id
            ))
            conn.commit()

        return existing

    def get_entity(self, entity_id: str) -> Optional[Entity]:
        """Get entity by ID."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT * FROM entities WHERE id = ?", (entity_id,))
            row = cursor.fetchone()
            if row:
                entity = self._row_to_entity(row)
                self._update_access(entity_id)
                return entity
        return None

    def get_entity_by_name(self, name: str) -> Optional[Entity]:
        """Get entity by canonical name or alias."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT * FROM entities WHERE canonical_name = ? OR aliases LIKE ?
            """, (name, f"%{name}%"))
            row = cursor.fetchone()
            if row:
                entity = self._row_to_entity(row)
                self._update_access(entity.id)
                return entity
        return None

    def _update_access(self, entity_id: str):
        """Update access count and timestamp."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE entities SET access_count = access_count + 1, last_accessed = ?
                WHERE id = ?
            """, (time.time(), entity_id))
            conn.commit()

    def add_relation(
        self,
        subject_id: str,
        predicate: str,
        object_id: str,
        properties: Optional[Dict[str, Any]] = None,
        confidence: float = 1.0,
        source: str = "user",
        evidence: Optional[List[str]] = None
    ) -> Relation:
        """Add a relation between two entities."""
        # Verify both entities exist
        if not self.get_entity(subject_id) or not self.get_entity(object_id):
            raise ValueError("Subject or object entity not found")

        relation_id = str(uuid.uuid4())
        now = time.time()
        properties = properties or {}
        evidence = evidence or []

        relation = Relation(
            id=relation_id,
            subject_id=subject_id,
            predicate=predicate,
            object_id=object_id,
            properties=properties,
            confidence=confidence,
            source=source,
            created_at=now,
            evidence=evidence
        )

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO relations (id, subject_id, predicate, object_id,
                                     properties, confidence, source, created_at, evidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                relation_id, subject_id, predicate, object_id,
                json.dumps(properties), confidence, source, now, json.dumps(evidence)
            ))
            conn.commit()

        return relation

    def get_relations(
        self,
        entity_id: Optional[str] = None,
        predicate: Optional[str] = None,
        direction: str = "both"  # "outgoing", "incoming", "both"
    ) -> List[Relation]:
        """Get relations for an entity."""
        conditions = []
        params = []

        if entity_id:
            if direction == "outgoing":
                conditions.append("subject_id = ?")
                params.append(entity_id)
            elif direction == "incoming":
                conditions.append("object_id = ?")
                params.append(entity_id)
            else:
                conditions.append("(subject_id = ? OR object_id = ?)")
                params.extend([entity_id, entity_id])

        if predicate:
            conditions.append("predicate = ?")
            params.append(predicate)

        where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(f"SELECT * FROM relations {where_clause}", params)
            return [self._row_to_relation(row) for row in cursor.fetchall()]

    def query_entities(
        self,
        entity_type: Optional[str] = None,
        min_confidence: float = 0.0,
        limit: int = 100,
        offset: int = 0
    ) -> List[Entity]:
        """Query entities with filters."""
        conditions = ["confidence >= ?"]
        params = [min_confidence]

        if entity_type:
            conditions.append("entity_type = ?")
            params.append(entity_type)

        where_clause = " AND ".join(conditions)
        query = f"""
            SELECT * FROM entities
            WHERE {where_clause}
            ORDER BY confidence DESC, access_count DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(query, params)
            return [self._row_to_entity(row) for row in cursor.fetchall()]

    def semantic_search_entities(
        self,
        query: str,
        entity_type: Optional[str] = None,
        top_k: int = 10,
        min_similarity: float = 0.5
    ) -> List[Tuple[Entity, float]]:
        """Semantic search for entities using vector embeddings."""
        if self.embedder is None:
            return []

        query_emb = self._get_embedding(query)
        if not query_emb:
            return []

        query_vec = np.array(query_emb, dtype=np.float32)

        with sqlite3.connect(self.db_path) as conn:
            sql = "SELECT * FROM entities WHERE embedding IS NOT NULL"
            params = []
            if entity_type:
                sql += " AND entity_type = ?"
                params.append(entity_type)

            cursor = conn.execute(sql, params)
            results = []
            for row in cursor.fetchall():
                entity = self._row_to_entity(row)
                if entity.embedding:
                    entity_vec = np.array(entity.embedding, dtype=np.float32)
                    sim = np.dot(query_vec, entity_vec) / (
                        np.linalg.norm(query_vec) * np.linalg.norm(entity_vec) + 1e-8
                    )
                    if sim >= min_similarity:
                        results.append((entity, float(sim)))

            results.sort(key=lambda x: x[1], reverse=True)
            return results[:top_k]

    def hybrid_search_entities(
        self,
        query: str,
        entity_type: Optional[str] = None,
        top_k: int = 10,
        semantic_weight: float = 0.6,
        confidence_weight: float = 0.2,
        recency_weight: float = 0.2
    ) -> List[Tuple[Entity, float]]:
        """Hybrid search combining semantic similarity, confidence, and recency."""
        semantic_results = self.semantic_search_entities(query, entity_type, top_k * 3)
        if not semantic_results:
            return []

        now = time.time()
        scored = []
        for entity, sem_score in semantic_results:
            # Confidence score
            conf_score = entity.confidence

            # Recency score (exponential decay, half-life ~30 days)
            age_days = (now - entity.updated_at) / 86400
            recency_score = np.exp(-age_days / 30)

            final_score = (
                semantic_weight * sem_score +
                confidence_weight * conf_score +
                recency_weight * recency_score
            )

            scored.append((entity, final_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def graph_traverse(
        self,
        start_entity_id: str,
        max_depth: int = 2,
        predicates: Optional[List[str]] = None,
        direction: str = "both"
    ) -> Dict[str, Any]:
        """Traverse knowledge graph from a starting entity."""
        visited = set()
        nodes = {}
        edges = []

        def traverse(entity_id: str, depth: int):
            if depth > max_depth or entity_id in visited:
                return
            visited.add(entity_id)

            entity = self.get_entity(entity_id)
            if entity:
                nodes[entity_id] = entity

            relations = self.get_relations(entity_id, direction=direction)
            for rel in relations:
                if predicates and rel.predicate not in predicates:
                    continue
                edges.append(rel)
                next_id = rel.object_id if rel.subject_id == entity_id else rel.subject_id
                traverse(next_id, depth + 1)

        traverse(start_entity_id, 0)
        return {"nodes": nodes, "edges": edges}

    def find_path(
        self,
        start_id: str,
        end_id: str,
        max_depth: int = 4
    ) -> Optional[List[Relation]]:
        """Find shortest path between two entities (BFS)."""
        from collections import deque

        queue = deque([(start_id, [])])
        visited = {start_id}

        while queue:
            current_id, path = queue.popleft()
            if len(path) >= max_depth:
                continue

            if current_id == end_id:
                return path

            relations = self.get_relations(current_id, direction="both")
            for rel in relations:
                next_id = rel.object_id if rel.subject_id == current_id else rel.subject_id
                if next_id not in visited:
                    visited.add(next_id)
                    queue.append((next_id, path + [rel]))

        return None

    def add_mention(
        self,
        entity_id: str,
        context: str,
        source: str = "conversation"
    ):
        """Record an entity mention in context."""
        mention_id = str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO entity_mentions (id, entity_id, context, source, timestamp)
                VALUES (?, ?, ?, ?, ?)
            """, (mention_id, entity_id, context, source, time.time()))
            conn.commit()

    def get_mentions(self, entity_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Get recent mentions of an entity."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT context, source, timestamp FROM entity_mentions
                WHERE entity_id = ? ORDER BY timestamp DESC LIMIT ?
            """, (entity_id, limit))
            return [
                {"context": row[0], "source": row[1], "timestamp": row[2]}
                for row in cursor.fetchall()
            ]

    def resolve_entity(self, name: str, context: str = "") -> Optional[Entity]:
        """Resolve a name mention to a canonical entity (entity linking)."""
        # First try exact match
        entity = self.get_entity_by_name(name)
        if entity:
            self.add_mention(entity.id, context)
            return entity

        # Try semantic search
        results = self.semantic_search_entities(name, top_k=5)
        if results:
            best_entity, score = results[0]
            if score > 0.7:
                self.add_mention(best_entity.id, context)
                return best_entity

        return None

    def deduplicate_entities(self, threshold: Optional[float] = None) -> int:
        """Find and merge near-duplicate entities."""
        threshold = threshold or self.deduplication_threshold
        merged_count = 0

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT id, canonical_name, simhash FROM entities WHERE simhash IS NOT NULL")
            entities = [(row[0], row[1], row[2]) for row in cursor.fetchall()]

        for i, (id1, name1, hash1) in enumerate(entities):
            for id2, name2, hash2 in entities[i+1:]:
                if hash1 and hash2:
                    sim = self._simhash_similarity(hash1, hash2)
                    if sim >= threshold:
                        e1 = self.get_entity(id1)
                        e2 = self.get_entity(id2)
                        if e1 and e2:
                            # Merge lower confidence into higher
                            if e1.confidence >= e2.confidence:
                                self._merge_entity(e1, e2.canonical_name, e2.aliases,
                                                 e2.description, e2.properties,
                                                 e2.confidence, e2.source)
                                self.delete_entity(e2.id)
                            else:
                                self._merge_entity(e2, e1.canonical_name, e1.aliases,
                                                 e1.description, e1.properties,
                                                 e1.confidence, e1.source)
                                self.delete_entity(e1.id)
                            merged_count += 1

        return merged_count

    def delete_entity(self, entity_id: str) -> bool:
        """Delete an entity and its relations."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM relations WHERE subject_id = ? OR object_id = ?",
                        (entity_id, entity_id))
            conn.execute("DELETE FROM entity_mentions WHERE entity_id = ?", (entity_id,))
            cursor = conn.execute("DELETE FROM entities WHERE id = ?", (entity_id,))
            conn.commit()
            return cursor.rowcount > 0

    def delete_relation(self, relation_id: str) -> bool:
        """Delete a relation."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM relations WHERE id = ?", (relation_id,))
            conn.commit()
            return cursor.rowcount > 0

    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM entities")
            entity_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT COUNT(*) FROM relations")
            relation_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT entity_type, COUNT(*) FROM entities GROUP BY entity_type")
            type_counts = dict(cursor.fetchall())

            cursor = conn.execute("SELECT predicate, COUNT(*) FROM relations GROUP BY predicate")
            predicate_counts = dict(cursor.fetchall())

        return {
            "entity_count": entity_count,
            "relation_count": relation_count,
            "entity_types": type_counts,
            "predicates": predicate_counts
        }

    def export_graph(self, output_path: str):
        """Export knowledge graph to JSON."""
        entities = self.query_entities(limit=10000)
        relations = []
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT * FROM relations")
            relations = [self._row_to_relation(row) for row in cursor.fetchall()]

        data = {
            "entities": [e.to_dict() for e in entities],
            "relations": [r.to_dict() for r in relations]
        }

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def _row_to_entity(self, row) -> Entity:
        embedding = None
        if row[6]:  # embedding blob
            embedding = self._deserialize_embedding(row[6])
        return Entity(
            id=row[0],
            canonical_name=row[1],
            aliases=json.loads(row[2]),
            entity_type=row[3],
            description=row[4],
            properties=json.loads(row[5]),
            embedding=embedding,
            confidence=row[7],
            source=row[8],
            created_at=row[9],
            updated_at=row[10],
            access_count=row[11],
            last_accessed=row[12],
            simhash=row[13]
        )

    def _row_to_relation(self, row) -> Relation:
        return Relation(
            id=row[0],
            subject_id=row[1],
            predicate=row[2],
            object_id=row[3],
            properties=json.loads(row[4]),
            confidence=row[5],
            source=row[6],
            created_at=row[7],
            evidence=json.loads(row[8])
        )

    def close(self):
        pass