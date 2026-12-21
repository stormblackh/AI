"""
P23-T6: Tenant Isolation for RAG Systems.

Implements cross-session/tenant isolation through:
- Row-level security (PostgreSQL)
- Namespace isolation (Qdrant, Pinecone, Weaviate)
- Separate index per tenant
- Query scoping and filtering
- Cross-tenant access prevention
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class IsolationLevel(str, Enum):
    """Isolation enforcement levels."""
    NONE = "none"                    # No isolation (single tenant)
    NAMESPACE = "namespace"          # Logical namespace separation
    ROW_LEVEL = "row_level"          # Database row-level security
    PHYSICAL = "physical"            # Separate physical indices
    HYBRID = "hybrid"                # Namespace + row-level


class VectorDBType(str, Enum):
    """Supported vector database types."""
    QDRANT = "qdrant"
    PINECONE = "pinecone"
    WEAVIATE = "weaviate"
    CHROMA = "chroma"
    MILVUS = "milvus"
    PGVECTOR = "pgvector"
    ELASTICSEARCH = "elasticsearch"
    CUSTOM = "custom"


@dataclass
class TenantConfig:
    """Configuration for a tenant."""
    tenant_id: str
    name: str
    isolation_level: IsolationLevel = IsolationLevel.NAMESPACE
    vector_db: VectorDBType = VectorDBType.QDRANT
    collection_prefix: str = ""
    index_name: str | None = None
    encryption_key: str | None = None
    max_documents: int | None = None
    max_storage_mb: int | None = None
    allowed_operations: list[str] = field(default_factory=lambda: ["read", "write", "search", "delete"])
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=lambda: __import__('time').time())


@dataclass
class TenantNamespace:
    """Resolved namespace for a tenant."""
    tenant_id: str
    collection_name: str
    index_name: str | None
    filter_condition: dict[str, Any]
    sql_where_clause: str
    sql_params: list[Any]
    encryption_context: str | None = None


@dataclass
class ScopedQuery:
    """Query scoped to a tenant."""
    original_query: str | dict[str, Any]
    tenant_id: str
    scoped_filter: dict[str, Any]
    sql_where: str | None = None
    vector_filter: dict[str, Any] | None = None
    allowed: bool = True
    denial_reason: str | None = None


class TenantIsolation:
    """
    Tenant Isolation for RAG Systems.
    
    Provides multi-tenant isolation at multiple levels:
    
    1. **Namespace Isolation**: Logical separation via collection/index prefixes
    2. **Row-Level Security**: PostgreSQL RLS policies for relational data
    3. **Physical Isolation**: Separate indices/collections per tenant
    4. **Hybrid**: Combination of namespace + row-level
    
    Supports major vector databases:
    - Qdrant (payload filtering)
    - Pinecone (namespace)
    - Weaviate (tenant isolation)
    - Chroma (collection per tenant)
    - Milvus (partition)
    - pgvector (RLS)
    - Elasticsearch (index per tenant)
    
    Example:
        isolation = TenantIsolation(default_level=IsolationLevel.HYBRID)
        
        # Register tenant
        isolation.register_tenant(TenantConfig(
            tenant_id="acme_corp",
            name="Acme Corporation",
            isolation_level=IsolationLevel.HYBRID,
            vector_db=VectorDBType.QDRANT,
        ))
        
        # Get scoped namespace
        namespace = isolation.get_namespace("acme_corp")
        
        # Scope a query
        scoped = isolation.isolate_query("acme_corp", {"query": "revenue", "top_k": 10})
    """
    
    def __init__(
        self,
        default_level: IsolationLevel = IsolationLevel.NAMESPACE,
        default_vector_db: VectorDBType = VectorDBType.QDRANT,
        collection_prefix: str = "tenant_",
        enable_rls: bool = True,
        encryption_enabled: bool = False,
        master_key: str | None = None,
    ):
        """
        Initialize Tenant Isolation.
        
        Args:
            default_level: Default isolation level for new tenants
            default_vector_db: Default vector database type
            collection_prefix: Prefix for tenant collections
            enable_rls: Enable PostgreSQL row-level security
            encryption_enabled: Enable per-tenant encryption
            master_key: Master key for encryption key derivation
        """
        self.default_level = default_level
        self.default_vector_db = default_vector_db
        self.collection_prefix = collection_prefix
        self.enable_rls = enable_rls
        self.encryption_enabled = encryption_enabled
        self.master_key = master_key or secrets.token_hex(32)
        
        self._tenants: dict[str, TenantConfig] = {}
        self._namespaces: dict[str, TenantNamespace] = {}
        self._rls_policies: dict[str, str] = {}
        
        logger.info(f"TenantIsolation initialized: level={default_level.value}, "
                    f"db={default_vector_db.value}, prefix={collection_prefix}")
    
    def register_tenant(self, config: TenantConfig) -> TenantNamespace:
        """
        Register a new tenant and create isolation namespace.
        
        Args:
            config: Tenant configuration
            
        Returns:
            Resolved TenantNamespace
        """
        if config.tenant_id in self._tenants:
            raise ValueError(f"Tenant already registered: {config.tenant_id}")
        
        # Validate tenant_id format
        if not self._validate_tenant_id(config.tenant_id):
            raise ValueError(f"Invalid tenant_id format: {config.tenant_id}")
        
        self._tenants[config.tenant_id] = config
        
        # Create namespace
        namespace = self._create_namespace(config)
        self._namespaces[config.tenant_id] = namespace
        
        # Generate RLS policy if enabled
        if self.enable_rls and config.isolation_level in (IsolationLevel.ROW_LEVEL, IsolationLevel.HYBRID):
            self._generate_rls_policy(config)
        
        logger.info(f"Registered tenant: {config.tenant_id} ({config.name})")
        return namespace
    
    def _validate_tenant_id(self, tenant_id: str) -> bool:
        """Validate tenant ID format."""
        # Alphanumeric, underscore, hyphen, 3-64 chars
        return bool(re.match(r'^[a-zA-Z0-9_-]{3,64}$', tenant_id))
    
    def _create_namespace(self, config: TenantConfig) -> TenantNamespace:
        """Create isolation namespace for tenant."""
        # Collection/index naming
        prefix = config.collection_prefix or self.collection_prefix
        collection_name = f"{prefix}{config.tenant_id}"
        
        # Vector DB specific naming
        if config.vector_db == VectorDBType.PINECONE:
            # Pinecone uses namespace within index
            index_name = config.index_name or "default"
            collection_name = config.tenant_id  # Used as namespace
        elif config.vector_db == VectorDBType.WEAVIATE:
            # Weaviate uses class name with tenant suffix
            collection_name = f"{prefix}{config.tenant_id}".replace("-", "_").replace(".", "_")
        elif config.vector_db == VectorDBType.CHROMA:
            # Chroma uses collection name
            pass
        elif config.vector_db == VectorDBType.MILVUS:
            # Milvus uses partition name
            collection_name = config.tenant_id
        elif config.vector_db == VectorDBType.PGVECTOR:
            # pgvector uses table with RLS
            collection_name = f"{prefix}{config.tenant_id}"
        elif config.vector_db == VectorDBType.ELASTICSEARCH:
            # Elasticsearch uses index name
            collection_name = f"{prefix}{config.tenant_id}".lower()
        
        # Build filter condition for vector DB
        filter_condition = self._build_vector_filter(config)
        
        # Build SQL WHERE clause for relational queries
        sql_where, sql_params = self._build_sql_where(config)
        
        # Encryption context
        encryption_context = None
        if self.encryption_enabled and config.encryption_key:
            encryption_context = self._derive_encryption_context(config.tenant_id)
        
        return TenantNamespace(
            tenant_id=config.tenant_id,
            collection_name=collection_name,
            index_name=config.index_name,
            filter_condition=filter_condition,
            sql_where_clause=sql_where,
            sql_params=sql_params,
            encryption_context=encryption_context,
        )
    
    def _build_vector_filter(self, config: TenantConfig) -> dict[str, Any]:
        """Build vector DB filter for tenant isolation."""
        if config.vector_db == VectorDBType.QDRANT:
            return {
                "must": [
                    {"key": "tenant_id", "match": {"value": config.tenant_id}}
                ]
            }
        elif config.vector_db == VectorDBType.PINECONE:
            return {"namespace": config.tenant_id}
        elif config.vector_db == VectorDBType.WEAVIATE:
            return {
                "operator": "Equal",
                "path": ["tenant_id"],
                "valueText": config.tenant_id,
            }
        elif config.vector_db == VectorDBType.CHROMA:
            return {"tenant_id": {"$eq": config.tenant_id}}
        elif config.vector_db == VectorDBType.MILVUS:
            return {"partition_name": config.tenant_id}
        elif config.vector_db == VectorDBType.ELASTICSEARCH:
            return {"term": {"tenant_id": config.tenant_id}}
        else:
            return {"tenant_id": config.tenant_id}
    
    def _build_sql_where(self, config: TenantConfig) -> tuple[str, list[Any]]:
        """Build SQL WHERE clause for tenant isolation."""
        if config.isolation_level in (IsolationLevel.ROW_LEVEL, IsolationLevel.HYBRID):
            return "tenant_id = %s", [config.tenant_id]
        return "1=1", []
    
    def _derive_encryption_context(self, tenant_id: str) -> str:
        """Derive encryption context for tenant."""
        return hashlib.sha256(f"{self.master_key}:{tenant_id}".encode()).hexdigest()[:32]
    
    def _generate_rls_policy(self, config: TenantConfig) -> None:
        """Generate PostgreSQL RLS policy for tenant."""
        table_name = f"{self.collection_prefix}{config.tenant_id}"
        
        policy = f"""
-- Enable RLS on table
ALTER TABLE {table_name} ENABLE ROW LEVEL SECURITY;

-- Policy for tenant isolation
CREATE POLICY tenant_isolation_{config.tenant_id} ON {table_name}
    USING (tenant_id = current_setting('app.current_tenant', true))
    WITH CHECK (tenant_id = current_setting('app.current_tenant', true));

-- Function to set tenant context
CREATE OR REPLACE FUNCTION set_tenant_context(tenant_id TEXT)
RETURNS VOID AS $$
BEGIN
    PERFORM set_config('app.current_tenant', tenant_id, false);
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;
"""
        self._rls_policies[config.tenant_id] = policy
        logger.debug(f"Generated RLS policy for tenant: {config.tenant_id}")
    
    def get_namespace(self, tenant_id: str) -> TenantNamespace:
        """
        Get resolved namespace for tenant.
        
        Args:
            tenant_id: Tenant identifier
            
        Returns:
            TenantNamespace with collection names, filters, etc.
        """
        if tenant_id not in self._namespaces:
            raise KeyError(f"Tenant not registered: {tenant_id}")
        return self._namespaces[tenant_id]
    
    def get_tenant_config(self, tenant_id: str) -> TenantConfig:
        """Get tenant configuration."""
        if tenant_id not in self._tenants:
            raise KeyError(f"Tenant not registered: {tenant_id}")
        return self._tenants[tenant_id]
    
    def isolate_query(
        self,
        tenant_id: str,
        query: str | dict[str, Any],
        operation: str = "search",
    ) -> ScopedQuery:
        """
        Scope a query to a specific tenant.
        
        Args:
            tenant_id: Tenant identifier
            query: Original query (string or dict)
            operation: Operation type (search, read, write, delete)
            
        Returns:
            ScopedQuery with tenant-specific filters applied
        """
        if tenant_id not in self._tenants:
            return ScopedQuery(
                original_query=query,
                tenant_id=tenant_id,
                scoped_filter={},
                allowed=False,
                denial_reason=f"Tenant not registered: {tenant_id}",
            )
        
        config = self._tenants[tenant_id]
        namespace = self._namespaces[tenant_id]
        
        # Check operation permission
        if operation not in config.allowed_operations:
            return ScopedQuery(
                original_query=query,
                tenant_id=tenant_id,
                scoped_filter={},
                allowed=False,
                denial_reason=f"Operation '{operation}' not allowed for tenant",
            )
        
        # Build scoped query based on type
        if isinstance(query, str):
            # SQL query - inject WHERE clause
            scoped_query = self._scope_sql_query(query, namespace)
            return ScopedQuery(
                original_query=query,
                tenant_id=tenant_id,
                scoped_filter=namespace.filter_condition,
                sql_where=scoped_query,
                allowed=True,
            )
        else:
            # Vector DB query dict - merge filters
            scoped_query = self._scope_vector_query(query, namespace)
            return ScopedQuery(
                original_query=query,
                tenant_id=tenant_id,
                scoped_filter=namespace.filter_condition,
                vector_filter=scoped_query,
                allowed=True,
            )
    
    def _scope_sql_query(self, query: str, namespace: TenantNamespace) -> str:
        """Inject tenant filter into SQL query."""
        # Simple approach: append WHERE clause
        # In production, use proper SQL parsing
        where_clause = namespace.sql_where_clause
        if where_clause and where_clause != "1=1":
            if "WHERE" in query.upper():
                return query.replace("WHERE", f"WHERE {where_clause} AND", 1)
            elif "WHERE" not in query.upper() and ("ORDER BY" in query.upper() or "LIMIT" in query.upper()):
                # Insert before ORDER BY or LIMIT
                for keyword in ["ORDER BY", "LIMIT", "OFFSET"]:
                    if keyword in query.upper():
                        return query.replace(keyword, f"WHERE {where_clause} {keyword}", 1)
            else:
                return f"{query} WHERE {where_clause}"
        return query
    
    def _scope_vector_query(self, query: dict[str, Any], namespace: TenantNamespace) -> dict[str, Any]:
        """Merge tenant filter into vector DB query."""
        scoped = query.copy()
        
        # Merge filter conditions
        existing_filter = scoped.get("filter") or scoped.get("query_filter") or {}
        
        if isinstance(existing_filter, dict) and "must" in existing_filter:
            # Qdrant style
            existing_filter["must"].append(namespace.filter_condition["must"][0])
        elif isinstance(existing_filter, dict):
            # Generic merge
            scoped["filter"] = {
                "must": [
                    namespace.filter_condition["must"][0],
                    *([existing_filter] if existing_filter else [])
                ]
            }
        else:
            scoped["filter"] = namespace.filter_condition
        
        # Set collection/index if not specified
        if "collection_name" not in scoped:
            scoped["collection_name"] = namespace.collection_name
        if namespace.index_name and "index_name" not in scoped:
            scoped["index_name"] = namespace.index_name
        
        return scoped
    
    def verify_cross_tenant_access(
        self,
        requesting_tenant: str,
        target_tenant: str,
        operation: str = "read",
    ) -> bool:
        """
        Verify if cross-tenant access is allowed.
        
        By default, denies all cross-tenant access.
        Override in subclass for specific policies.
        """
        if requesting_tenant == target_tenant:
            return True
        
        # Check if requesting tenant has explicit permission
        requester_config = self._tenants.get(requesting_tenant)
        if requester_config and "cross_tenant_access" in requester_config.metadata:
            allowed_tenants = requester_config.metadata["cross_tenant_access"]
            if target_tenant in allowed_tenants:
                return True
        
        logger.warning(f"Cross-tenant access denied: {requesting_tenant} -> {target_tenant}")
        return False
    
    def list_tenants(self) -> list[TenantConfig]:
        """List all registered tenants."""
        return list(self._tenants.values())
    
    def remove_tenant(self, tenant_id: str) -> bool:
        """Remove tenant registration."""
        if tenant_id in self._tenants:
            del self._tenants[tenant_id]
            del self._namespaces[tenant_id]
            if tenant_id in self._rls_policies:
                del self._rls_policies[tenant_id]
            logger.info(f"Removed tenant: {tenant_id}")
            return True
        return False
    
    def get_rls_policy(self, tenant_id: str) -> str | None:
        """Get generated RLS policy for tenant."""
        return self._rls_policies.get(tenant_id)
    
    def get_all_rls_policies(self) -> str:
        """Get all RLS policies combined."""
        return "\n".join(self._rls_policies.values())
    
    def create_tenant_token(self, tenant_id: str, ttl_seconds: int = 3600) -> str:
        """Create a scoped access token for tenant (JWT-like)."""
        import time
        payload = {
            "tenant_id": tenant_id,
            "iat": time.time(),
            "exp": time.time() + ttl_seconds,
            "scope": ["read", "write", "search"],
        }
        # In production, sign with proper JWT library
        token_data = f"{tenant_id}:{payload['exp']}:{payload['scope']}"
        signature = hashlib.sha256(f"{self.master_key}:{token_data}".encode()).hexdigest()[:16]
        return f"{token_data}:{signature}"
    
    def verify_tenant_token(self, token: str) -> tuple[bool, str | None]:
        """Verify tenant access token."""
        try:
            parts = token.split(":")
            if len(parts) != 4:
                return False, None
            
            tenant_id, exp_str, scope_str, signature = parts
            exp = float(exp_str)
            
            import time
            if time.time() > exp:
                return False, None
            
            token_data = f"{tenant_id}:{exp_str}:{scope_str}"
            expected_sig = hashlib.sha256(f"{self.master_key}:{token_data}".encode()).hexdigest()[:16]
            
            if signature != expected_sig:
                return False, None
            
            if tenant_id not in self._tenants:
                return False, None
            
            return True, tenant_id
        except Exception:
            return False, None


# Convenience function
def create_isolation(
    tenant_id: str,
    name: str,
    isolation_level: IsolationLevel = IsolationLevel.NAMESPACE,
    vector_db: VectorDBType = VectorDBType.QDRANT,
) -> tuple[TenantIsolation, TenantNamespace]:
    """Quick setup for single tenant isolation."""
    isolation = TenantIsolation(default_level=isolation_level, default_vector_db=vector_db)
    namespace = isolation.register_tenant(TenantConfig(
        tenant_id=tenant_id,
        name=name,
        isolation_level=isolation_level,
        vector_db=vector_db,
    ))
    return isolation, namespace


# Import secrets at module level
import secrets
