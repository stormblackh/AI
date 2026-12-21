"""
P4-T7: GraphRAG - Graph-based Retrieval Augmented Generation

Implements GraphRAG with:
- Entity and relation extraction from documents
- Knowledge graph construction (Neo4j/Graphiti)
- Community detection and summarization
- Hybrid vector + graph retrieval
- Global queries via community summaries
- Local queries via entity/relation traversal
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class GraphBackend(Enum):
    """Supported graph backends."""

    NEO4J = "neo4j"
    GRAPHITI = "graphiti"
    NETWORKX = "networkx"  # In-memory fallback


class QueryType(Enum):
    """Types of GraphRAG queries."""

    LOCAL = "local"  # Entity-centric, specific facts
    GLOBAL = "global"  # Community-centric, broad themes
    HYBRID = "hybrid"  # Both


@dataclass
class GraphRAGConfig:
    """Configuration for GraphRAG."""

    # Backend
    backend: GraphBackend = GraphBackend.NETWORKX

    # Neo4j settings
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "neo4j"

    # Graphiti settings
    graphiti_group_id: str = "default"

    # Embedding
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_device: str = "cpu"

    # Extraction
    llm_model: str = "gpt-4o-mini"  # For entity/relation extraction
    llm_temperature: float = 0.1
    max_entities_per_chunk: int = 10
    max_relations_per_chunk: int = 15

    # Community detection
    community_algorithm: str = "leiden"  # leiden, louvain, label_propagation
    community_resolution: float = 1.0
    min_community_size: int = 3
    max_community_size: int = 100

    # Summarization
    summary_model: str = "gpt-4o-mini"
    summary_max_tokens: int = 500
    summary_prompt_template: str | None = None

    # Retrieval
    vector_top_k: int = 20
    graph_top_k: int = 10
    hybrid_alpha: float = 0.5  # Weight for vector vs graph
    max_hops: int = 2  # Graph traversal depth

    # Inference
    batch_size: int = 32


@dataclass
class Entity:
    """Knowledge graph entity."""

    id: str
    name: str
    type: str  # PERSON, ORGANIZATION, LOCATION, CONCEPT, etc.
    description: str = ""
    properties: dict[str, Any] = field(default_factory=dict)
    embedding: np.ndarray | None = None


@dataclass
class Relation:
    """Knowledge graph relation."""

    id: str
    source_id: str
    target_id: str
    type: str  # RELATED_TO, PART_OF, IS_A, etc.
    description: str = ""
    properties: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0


@dataclass
class Community:
    """Community of entities."""

    id: str
    entity_ids: list[str]
    level: int  # Hierarchy level
    summary: str = ""
    summary_embedding: np.ndarray | None = None
    size: int = 0


@dataclass
class GraphRAGResult:
    """GraphRAG retrieval result."""

    query: str
    query_type: QueryType
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    communities: list[Community] = field(default_factory=list)
    vector_results: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class GraphRAG:
    """
    GraphRAG implementation with hybrid vector + graph retrieval.

    Usage:
        config = GraphRAGConfig(backend=GraphBackend.NEO4J)
        graphrag = GraphRAG(config)
        graphrag.ingest(documents)
        result = graphrag.query("What is the relationship between X and Y?")
    """

    def __init__(self, config: GraphRAGConfig | None = None):
        self.config = config or GraphRAGConfig()
        self._embedding_model: SentenceTransformer | None = None
        self._graph: Any = None  # NetworkX Graph or Neo4j driver
        self._graphiti: Any = None
        self._entities: dict[str, Entity] = {}
        self._relations: dict[str, Relation] = {}
        self._communities: dict[str, Community] = {}
        self._entity_embeddings: np.ndarray | None = None
        self._entity_ids: list[str] = []

        self._init_backend()

    @property
    def embedding_model(self) -> SentenceTransformer:
        """Lazy load embedding model."""
        if self._embedding_model is None:
            logger.info(f"Loading embedding model: {self.config.embedding_model}")
            self._embedding_model = SentenceTransformer(
                self.config.embedding_model, device=self.config.embedding_device
            )
        return self._embedding_model

    def _init_backend(self) -> None:
        """Initialize graph backend."""
        if self.config.backend == GraphBackend.NEO4J:
            self._init_neo4j()
        elif self.config.backend == GraphBackend.GRAPHITI:
            self._init_graphiti()
        else:
            self._init_networkx()

    def _init_neo4j(self) -> None:
        """Initialize Neo4j connection."""
        try:
            from neo4j import GraphDatabase

            self._graph = GraphDatabase.driver(
                self.config.neo4j_uri,
                auth=(self.config.neo4j_user, self.config.neo4j_password),
            )
            # Verify connection
            with self._graph.session(database=self.config.neo4j_database) as session:
                session.run("RETURN 1")
            logger.info("Connected to Neo4j")
        except ImportError:
            logger.warning("neo4j driver not installed, falling back to NetworkX")
            self._init_networkx()
        except Exception as e:
            logger.warning(f"Failed to connect to Neo4j: {e}, falling back to NetworkX")
            self._init_networkx()

    def _init_graphiti(self) -> None:
        """Initialize Graphiti client."""
        try:
            from graphiti_core import Graphiti

            self._graphiti = Graphiti(
                self.config.neo4j_uri,
                self.config.neo4j_user,
                self.config.neo4j_password,
            )
            logger.info("Initialized Graphiti")
        except ImportError:
            logger.warning("graphiti-core not installed, falling back to NetworkX")
            self._init_networkx()
        except Exception as e:
            logger.warning(f"Failed to initialize Graphiti: {e}, falling back to NetworkX")
            self._init_networkx()

    def _init_networkx(self) -> None:
        """Initialize in-memory NetworkX graph."""
        try:
            import networkx as nx

            self._graph = nx.MultiDiGraph()
            logger.info("Initialized NetworkX in-memory graph")
        except ImportError:
            raise ImportError("networkx not installed. Install with: pip install networkx")

    def ingest(self, documents: list[dict[str, Any]]) -> None:
        """
        Ingest documents: extract entities/relations, build graph, detect communities.

        Args:
            documents: List of dicts with 'content', 'metadata'
        """
        logger.info(f"Ingesting {len(documents)} documents...")

        all_entities = []
        all_relations = []

        for doc in documents:
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})

            # Extract entities and relations
            entities, relations = self._extract_entities_relations(content, metadata)
            all_entities.extend(entities)
            all_relations.extend(relations)

        # Deduplicate entities
        unique_entities = self._deduplicate_entities(all_entities)

        # Build embeddings for entities
        self._embed_entities(unique_entities)

        # Add to graph
        self._add_to_graph(unique_entities, all_relations)

        # Detect communities
        self._detect_communities()

        # Generate community summaries
        self._summarize_communities()

        logger.info(
            f"Ingested: {len(unique_entities)} entities, "
            f"{len(all_relations)} relations, "
            f"{len(self._communities)} communities"
        )

    def _extract_entities_relations(
        self, content: str, metadata: dict[str, Any]
    ) -> tuple[list[Entity], list[Relation]]:
        """Extract entities and relations using LLM."""
        # This is a placeholder - in production, use LLM with structured output
        # For now, use simple heuristic extraction

        entities = []
        relations = []

        # Simple pattern-based extraction (replace with LLM)
        import re

        # Extract capitalized words as potential entities
        words = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", content)
        entity_counts: dict[str, int] = {}
        for word in words:
            if len(word) > 2:
                entity_counts[word] = entity_counts.get(word, 0) + 1

        # Create entities from frequent terms
        for name, count in entity_counts.items():
            if count >= 2:  # Appears at least twice
                entity = Entity(
                    id=str(uuid.uuid4()),
                    name=name,
                    type="CONCEPT",
                    description=f"Mentioned {count} times in document",
                    properties={"frequency": count, "source": metadata.get("source", "")},
                )
                entities.append(entity)

        # Create simple co-occurrence relations
        entity_names = [e.name for e in entities]
        for i, e1 in enumerate(entity_names):
            for e2 in entity_names[i + 1 : i + 4]:  # Window of 3
                relation = Relation(
                    id=str(uuid.uuid4()),
                    source_id=entities[i].id,
                    target_id=entities[entity_names.index(e2)].id,
                    type="CO_OCCURS_WITH",
                    description=f"Co-occurs in text",
                    weight=1.0,
                )
                relations.append(relation)

        return entities, relations

    def _deduplicate_entities(self, entities: list[Entity]) -> list[Entity]:
        """Deduplicate entities by name."""
        seen: dict[str, Entity] = {}
        for entity in entities:
            key = entity.name.lower()
            if key not in seen:
                seen[key] = entity
            else:
                # Merge properties
                seen[key].properties["frequency"] = (
                    seen[key].properties.get("frequency", 0) + entity.properties.get("frequency", 0)
                )
        return list(seen.values())

    def _embed_entities(self, entities: list[Entity]) -> None:
        """Generate embeddings for entities."""
        if not entities:
            return

        # Create embedding text: name + type + description
        texts = [f"{e.name} ({e.type}): {e.description}" for e in entities]

        embeddings = self.embedding_model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        for entity, emb in zip(entities, embeddings):
            entity.embedding = emb
            self._entities[entity.id] = entity

        # Rebuild embedding matrix
        self._entity_ids = list(self._entities.keys())
        self._entity_embeddings = np.vstack([self._entities[eid].embedding for eid in self._entity_ids])

    def _add_to_graph(self, entities: list[Entity], relations: list[Relation]) -> None:
        """Add entities and relations to graph backend."""
        for entity in entities:
            self._add_entity_to_graph(entity)

        for relation in relations:
            self._add_relation_to_graph(relation)
            self._relations[relation.id] = relation

    def _add_entity_to_graph(self, entity: Entity) -> None:
        """Add entity to graph backend."""
        if self.config.backend == GraphBackend.NEO4J:
            with self._graph.session(database=self.config.neo4j_database) as session:
                session.run(
                    """
                    MERGE (e:Entity {id: $id})
                    SET e.name = $name, e.type = $type, e.description = $description
                    """,
                    id=entity.id,
                    name=entity.name,
                    type=entity.type,
                    description=entity.description,
                )
        elif self.config.backend == GraphBackend.GRAPHITI:
            # Graphiti handles this differently
            pass
        else:
            # NetworkX
            self._graph.add_node(
                entity.id,
                name=entity.name,
                type=entity.type,
                description=entity.description,
                **entity.properties,
            )

    def _add_relation_to_graph(self, relation: Relation) -> None:
        """Add relation to graph backend."""
        if self.config.backend == GraphBackend.NEO4J:
            with self._graph.session(database=self.config.neo4j_database) as session:
                session.run(
                    f"""
                    MATCH (s:Entity {{id: $source_id}}), (t:Entity {{id: $target_id}})
                    MERGE (s)-[r:{relation.type} {{id: $id}}]->(t)
                    SET r.description = $description, r.weight = $weight
                    """,
                    source_id=relation.source_id,
                    target_id=relation.target_id,
                    id=relation.id,
                    description=relation.description,
                    weight=relation.weight,
                )
        elif self.config.backend == GraphBackend.GRAPHITI:
            pass
        else:
            self._graph.add_edge(
                relation.source_id,
                relation.target_id,
                key=relation.id,
                type=relation.type,
                description=relation.description,
                weight=relation.weight,
                **relation.properties,
            )

    def _detect_communities(self) -> None:
        """Detect communities in the graph."""
        if self.config.backend != GraphBackend.NETWORKX:
            logger.info("Community detection only implemented for NetworkX backend")
            return

        try:
            import networkx as nx
            from networkx.algorithms.community import leiden_communities, louvain_communities

            # Convert to undirected for community detection
            undirected = self._graph.to_undirected()

            if self.config.community_algorithm == "leiden":
                communities = leiden_communities(undirected, resolution=self.config.community_resolution)
            elif self.config.community_algorithm == "louvain":
                communities = louvain_communities(undirected, resolution=self.config.community_resolution)
            else:
                # Label propagation
                from networkx.algorithms.community import label_propagation_communities

                communities = label_propagation_communities(undirected)

            for level, comms in enumerate(communities):
                for i, comm in enumerate(comms):
                    entity_ids = list(comm)
                    if len(entity_ids) < self.config.min_community_size:
                        continue
                    if len(entity_ids) > self.config.max_community_size:
                        entity_ids = entity_ids[: self.config.max_community_size]

                    community = Community(
                        id=f"community_{level}_{i}",
                        entity_ids=entity_ids,
                        level=level,
                        size=len(entity_ids),
                    )
                    self._communities[community.id] = community

        except Exception as e:
            logger.warning(f"Community detection failed: {e}")

    def _summarize_communities(self) -> None:
        """Generate summaries for communities (placeholder - would use LLM)."""
        for community in self._communities.values():
            entity_names = [self._entities[eid].name for eid in community.entity_ids if eid in self._entities]
            community.summary = f"Community of {len(entity_names)} entities: {', '.join(entity_names[:10])}"

            # Embed summary
            if community.summary:
                emb = self.embedding_model.encode(
                    [community.summary], normalize_embeddings=True, convert_to_numpy=True
                )[0]
                community.summary_embedding = emb

    def query(
        self,
        query: str,
        query_type: QueryType = QueryType.HYBRID,
        top_k: int = 10,
    ) -> GraphRAGResult:
        """
        Query the GraphRAG system.

        Args:
            query: User query
            query_type: LOCAL, GLOBAL, or HYBRID
            top_k: Number of results

        Returns:
            GraphRAGResult with entities, relations, communities, and answer
        """
        logger.info(f"Querying GraphRAG: {query} (type: {query_type.value})")

        # Embed query
        query_emb = self.embedding_model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        )[0]

        result = GraphRAGResult(query=query, query_type=query_type)

        if query_type in (QueryType.LOCAL, QueryType.HYBRID):
            # Local query: find relevant entities and traverse
            local_result = self._local_query(query, query_emb, top_k)
            result.entities.extend(local_result.entities)
            result.relations.extend(local_result.relations)
            result.vector_results.extend(local_result.vector_results)

        if query_type in (QueryType.GLOBAL, QueryType.HYBRID):
            # Global query: search community summaries
            global_result = self._global_query(query, query_emb, top_k)
            result.communities.extend(global_result.communities)
            result.vector_results.extend(global_result.vector_results)

        # Generate answer (placeholder)
        result.answer = self._generate_answer(query, result)

        return result

    def _local_query(
        self, query: str, query_emb: np.ndarray, top_k: int
    ) -> GraphRAGResult:
        """Local query: entity-centric retrieval."""
        result = GraphRAGResult(query=query, query_type=QueryType.LOCAL)

        if self._entity_embeddings is None or len(self._entity_ids) == 0:
            return result

        # Vector search for entities
        scores = np.dot(self._entity_embeddings, query_emb)
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        # Get top entities
        for idx in top_indices:
            entity = self._entities[self._entity_ids[idx]]
            result.entities.append(entity)
            result.vector_results.append(
                {"entity_id": entity.id, "name": entity.name, "score": float(scores[idx])}
            )

        # Traverse relations for top entities
        for entity in result.entities[:5]:  # Limit traversal
            relations = self._get_entity_relations(entity.id, max_hops=self.config.max_hops)
            result.relations.extend(relations)

        return result

    def _global_query(
        self, query: str, query_emb: np.ndarray, top_k: int
    ) -> GraphRAGResult:
        """Global query: community-centric retrieval."""
        result = GraphRAGResult(query=query, query_type=QueryType.GLOBAL)

        if not self._communities:
            return result

        # Search community summaries
        community_summaries = [
            (cid, c.summary_embedding) for cid, c in self._communities.items() if c.summary_embedding is not None
        ]

        if not community_summaries:
            return result

        comm_ids = [c[0] for c in community_summaries]
        comm_embs = np.vstack([c[1] for c in community_summaries])

        scores = np.dot(comm_embs, query_emb)
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        for idx in top_indices:
            community = self._communities[comm_ids[idx]]
            result.communities.append(community)
            result.vector_results.append(
                {"community_id": community.id, "summary": community.summary, "score": float(scores[idx])}
            )

        return result

    def _get_entity_relations(self, entity_id: str, max_hops: int = 2) -> list[Relation]:
        """Get relations for an entity up to max_hops."""
        relations = []

        if self.config.backend == GraphBackend.NETWORKX:
            # BFS traversal
            visited = set()
            queue = [(entity_id, 0)]

            while queue:
                current_id, hops = queue.pop(0)
                if current_id in visited or hops >= max_hops:
                    continue
                visited.add(current_id)

                for _, target_id, edge_data in self._graph.out_edges(current_id, data=True):
                    if "key" in edge_data:
                        rel_id = edge_data["key"]
                        if rel_id in self._relations:
                            relations.append(self._relations[rel_id])
                            queue.append((target_id, hops + 1))

                for source_id, _, edge_data in self._graph.in_edges(current_id, data=True):
                    if "key" in edge_data:
                        rel_id = edge_data["key"]
                        if rel_id in self._relations:
                            relations.append(self._relations[rel_id])
                            queue.append((source_id, hops + 1))

        return relations

    def _generate_answer(self, query: str, result: GraphRAGResult) -> str:
        """Generate answer from retrieval results (placeholder for LLM generation)."""
        parts = [f"Query: {query}"]

        if result.entities:
            parts.append("\nRelevant Entities:")
            for e in result.entities[:5]:
                parts.append(f"  - {e.name} ({e.type}): {e.description[:100]}")

        if result.relations:
            parts.append("\nRelevant Relations:")
            for r in result.relations[:5]:
                src = self._entities.get(r.source_id)
                tgt = self._entities.get(r.target_id)
                if src and tgt:
                    parts.append(f"  - {src.name} --[{r.type}]--> {tgt.name}")

        if result.communities:
            parts.append("\nRelevant Communities:")
            for c in result.communities[:3]:
                parts.append(f"  - {c.summary[:200]}")

        return "\n".join(parts)

    def close(self) -> None:
        """Close connections."""
        if self._graph and hasattr(self._graph, "close"):
            self._graph.close()
        if self._graphiti and hasattr(self._graphiti, "close"):
            self._graphiti.close()