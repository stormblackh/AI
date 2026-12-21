#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Database MCP Server - Unified database operations.

Provides:
- Tool `db_query`: engine (postgres|mysql|sqlite|supabase), connection (dsn|env_var), query, params
- Tool `db_schema`: engine, connection -> tables with columns
- Tool `db_transaction`: engine, connection, queries[] (atomic)
- Connection pooling: cache pools per (engine, dsn), max 10 connections
- Support: psycopg (PostgreSQL), pymysql (MySQL), sqlite3, supabase-py
- SSL/TLS config via connection string
"""
import sys
import os
import asyncio
import json
import logging
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from contextlib import asynccontextmanager
from urllib.parse import urlparse, parse_qs

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from mcp_server_base import MCPServerBase, TransportType, run_server


class DatabaseEngine(Enum):
    POSTGRES = "postgres"
    MYSQL = "mysql"
    SQLITE = "sqlite"
    SUPABASE = "supabase"


@dataclass
class PoolConfig:
    min_size: int = 1
    max_size: int = 10
    timeout: float = 30.0
    command_timeout: float = 60.0


@dataclass
class ConnectionInfo:
    engine: DatabaseEngine
    dsn: str
    pool: Any = None
    created_at: float = field(default_factory=lambda: __import__('time').time())
    in_use: int = 0


class DatabasePoolManager:
    """Manages connection pools for different database engines."""
    
    def __init__(self, default_config: Optional[PoolConfig] = None):
        self.default_config = default_config or PoolConfig()
        self._pools: Dict[str, ConnectionInfo] = {}
        self._lock = asyncio.Lock()
    
    def _make_key(self, engine: DatabaseEngine, dsn: str) -> str:
        return f"{engine.value}:{dsn}"
    
    async def get_pool(self, engine: DatabaseEngine, dsn: str, config: Optional[PoolConfig] = None) -> Any:
        """Get or create a connection pool."""
        key = self._make_key(engine, dsn)
        config = config or self.default_config
        
        async with self._lock:
            if key in self._pools:
                return self._pools[key].pool
            
            pool = await self._create_pool(engine, dsn, config)
            self._pools[key] = ConnectionInfo(
                engine=engine,
                dsn=dsn,
                pool=pool
            )
            return pool
    
    async def _create_pool(self, engine: DatabaseEngine, dsn: str, config: PoolConfig) -> Any:
        """Create a new connection pool for the engine."""
        if engine == DatabaseEngine.POSTGRES:
            return await self._create_postgres_pool(dsn, config)
        elif engine == DatabaseEngine.MYSQL:
            return await self._create_mysql_pool(dsn, config)
        elif engine == DatabaseEngine.SQLITE:
            return await self._create_sqlite_pool(dsn, config)
        elif engine == DatabaseEngine.SUPABASE:
            return await self._create_supabase_pool(dsn, config)
        else:
            raise ValueError(f"Unsupported engine: {engine}")
    
    async def _create_postgres_pool(self, dsn: str, config: PoolConfig):
        """Create PostgreSQL connection pool using psycopg."""
        try:
            import psycopg_pool
            import psycopg
        except ImportError:
            raise RuntimeError("psycopg and psycopg_pool required for PostgreSQL: pip install psycopg psycopg-pool")
        
        # Parse DSN for psycopg
        pool = psycopg_pool.AsyncConnectionPool(
            dsn,
            min_size=config.min_size,
            max_size=config.max_size,
            timeout=config.timeout,
            kwargs={"autocommit": True, "connect_timeout": config.command_timeout}
        )
        await pool.open()
        return pool
    
    async def _create_mysql_pool(self, dsn: str, config: PoolConfig):
        """Create MySQL connection pool using pymysql."""
        try:
            import aiomysql
        except ImportError:
            raise RuntimeError("aiomysql required for MySQL: pip install aiomysql")
        
        # Parse MySQL DSN
        parsed = urlparse(dsn)
        pool = await aiomysql.create_pool(
            host=parsed.hostname or "localhost",
            port=parsed.port or 3306,
            user=parsed.username or "root",
            password=parsed.password or "",
            db=parsed.path.lstrip("/") if parsed.path else None,
            minsize=config.min_size,
            maxsize=config.max_size,
            connect_timeout=config.timeout,
            autocommit=True,
        )
        return pool
    
    async def _create_sqlite_pool(self, dsn: str, config: PoolConfig):
        """Create SQLite connection pool (single connection with check_same_thread=False)."""
        import aiosqlite
        
        # Extract path from DSN (sqlite:///path or sqlite:////absolute/path)
        parsed = urlparse(dsn)
        path = parsed.path
        if parsed.netloc:
            path = "/" + parsed.netloc + path
        
        # For SQLite, we use a simple connection manager
        class SQLitePool:
            def __init__(self, db_path: str):
                self.db_path = db_path
                self._conn = None
                self._lock = asyncio.Lock()
            
            async def acquire(self):
                async with self._lock:
                    if self._conn is None:
                        self._conn = await aiosqlite.connect(
                            self.db_path,
                            timeout=config.timeout,
                            check_same_thread=False
                        )
                        self._conn.row_factory = aiosqlite.Row
                    return self._conn
            
            async def release(self, conn):
                pass  # SQLite uses single connection
            
            async def close(self):
                if self._conn:
                    await self._conn.close()
                    self._conn = None
        
        pool = SQLitePool(path)
        return pool
    
    async def _create_supabase_pool(self, dsn: str, config: PoolConfig):
        """Create Supabase connection pool (uses PostgreSQL under the hood)."""
        # Supabase uses PostgreSQL protocol
        return await self._create_postgres_pool(dsn, config)
    
    async def close_pool(self, engine: DatabaseEngine, dsn: str):
        """Close a specific pool."""
        key = self._make_key(engine, dsn)
        async with self._lock:
            if key in self._pools:
                pool_info = self._pools[key]
                pool = pool_info.pool
                
                if engine == DatabaseEngine.SQLITE:
                    await pool.close()
                elif hasattr(pool, 'close'):
                    await pool.close()
                
                del self._pools[key]
    
    async def close_all(self):
        """Close all pools."""
        async with self._lock:
            for key, pool_info in list(self._pools.items()):
                pool = pool_info.pool
                if pool_info.engine == DatabaseEngine.SQLITE:
                    await pool.close()
                elif hasattr(pool, 'close'):
                    await pool.close()
            self._pools.clear()


class DatabaseMCPServer(MCPServerBase):
    """Unified database MCP server with multiple engine support."""
    
    def __init__(
        self,
        name: str = "database-server",
        version: str = "1.0.0",
        transport: TransportType = TransportType.STDIO,
        host: str = "127.0.0.1",
        port: int = 8012,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name, version, transport, host, port, config)
        
        self.pool_manager = DatabasePoolManager()
        self.default_pool_config = PoolConfig(
            min_size=config.get("pool_min_size", 1) if config else 1,
            max_size=config.get("pool_max_size", 10) if config else 10,
            timeout=config.get("pool_timeout", 30.0) if config else 30.0,
            command_timeout=config.get("command_timeout", 60.0) if config else 60.0,
        )
    
    def _resolve_connection(self, connection: str) -> str:
        """Resolve connection string from env var if needed."""
        if connection.startswith("env:"):
            env_var = connection[4:]
            value = os.environ.get(env_var)
            if not value:
                raise ValueError(f"Environment variable {env_var} not set")
            return value
        return connection
    
    @asynccontextmanager
    async def _get_connection(self, engine: DatabaseEngine, dsn: str):
        """Context manager for acquiring and releasing connections."""
        pool = await self.pool_manager.get_pool(engine, dsn, self.default_pool_config)
        
        if engine == DatabaseEngine.SQLITE:
            conn = await pool.acquire()
            try:
                yield conn
            finally:
                await pool.release(conn)
        elif engine in (DatabaseEngine.POSTGRES, DatabaseEngine.SUPABASE):
            import psycopg_pool
            async with pool.connection() as conn:
                yield conn
        elif engine == DatabaseEngine.MYSQL:
            async with pool.acquire() as conn:
                yield conn
        else:
            raise ValueError(f"Unsupported engine: {engine}")
    
    async def _execute_query(self, engine: DatabaseEngine, conn: Any, query: str, params: Optional[List] = None) -> Dict[str, Any]:
        """Execute a query and return results."""
        params = params or []
        
        if engine == DatabaseEngine.POSTGRES or engine == DatabaseEngine.SUPABASE:
            async with conn.cursor() as cur:
                await cur.execute(query, params)
                if cur.description:
                    columns = [desc[0] for desc in cur.description]
                    rows = await cur.fetchall()
                    return {
                        "columns": columns,
                        "rows": [list(row) for row in rows],
                        "row_count": len(rows)
                    }
                else:
                    return {
                        "columns": [],
                        "rows": [],
                        "row_count": cur.rowcount
                    }
        
        elif engine == DatabaseEngine.MYSQL:
            async with conn.cursor() as cur:
                await cur.execute(query, params)
                if cur.description:
                    columns = [desc[0] for desc in cur.description]
                    rows = await cur.fetchall()
                    return {
                        "columns": columns,
                        "rows": [list(row) for row in rows],
                        "row_count": len(rows)
                    }
                else:
                    return {
                        "columns": [],
                        "rows": [],
                        "row_count": cur.rowcount
                    }
        
        elif engine == DatabaseEngine.SQLITE:
            async with conn.execute(query, params) as cur:
                rows = await cur.fetchall()
                if cur.description:
                    columns = [desc[0] for desc in cur.description]
                    return {
                        "columns": columns,
                        "rows": [list(row) for row in rows],
                        "row_count": len(rows)
                    }
                else:
                    return {
                        "columns": [],
                        "rows": [],
                        "row_count": cur.rowcount
                    }
        
        raise ValueError(f"Unsupported engine: {engine}")
    
    async def _get_schema(self, engine: DatabaseEngine, conn: Any) -> List[Dict[str, Any]]:
        """Get database schema."""
        if engine == DatabaseEngine.POSTGRES or engine == DatabaseEngine.SUPABASE:
            query = """
                SELECT table_name, column_name, data_type, is_nullable, column_default
                FROM information_schema.columns
                WHERE table_schema = 'public'
                ORDER BY table_name, ordinal_position
            """
            result = await self._execute_query(engine, conn, query)
            
            tables = {}
            for row in result["rows"]:
                table_name = row[0]
                if table_name not in tables:
                    tables[table_name] = {"name": table_name, "columns": []}
                tables[table_name]["columns"].append({
                    "name": row[1],
                    "type": row[2],
                    "nullable": row[3] == "YES",
                    "default": row[4]
                })
            return list(tables.values())
        
        elif engine == DatabaseEngine.MYSQL:
            query = """
                SELECT table_name, column_name, data_type, is_nullable, column_default
                FROM information_schema.columns
                WHERE table_schema = DATABASE()
                ORDER BY table_name, ordinal_position
            """
            result = await self._execute_query(engine, conn, query)
            
            tables = {}
            for row in result["rows"]:
                table_name = row[0]
                if table_name not in tables:
                    tables[table_name] = {"name": table_name, "columns": []}
                tables[table_name]["columns"].append({
                    "name": row[1],
                    "type": row[2],
                    "nullable": row[3] == "YES",
                    "default": row[4]
                })
            return list(tables.values())
        
        elif engine == DatabaseEngine.SQLITE:
            # Get tables
            tables_query = "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            tables_result = await self._execute_query(engine, conn, tables_query)
            
            tables = []
            for row in tables_result["rows"]:
                table_name = row[0]
                # Get columns for each table
                pragma_query = f"PRAGMA table_info({table_name})"
                cols_result = await self._execute_query(engine, conn, pragma_query)
                
                columns = []
                for col_row in cols_result["rows"]:
                    columns.append({
                        "name": col_row[1],
                        "type": col_row[2],
                        "nullable": not col_row[3],
                        "default": col_row[4]
                    })
                
                tables.append({"name": table_name, "columns": columns})
            
            return tables
        
        raise ValueError(f"Unsupported engine for schema: {engine}")
    
    async def register_tools(self):
        @self.tool(
            "db_query",
            "Execute a database query",
            {
                "type": "object",
                "properties": {
                    "engine": {"type": "string", "enum": ["postgres", "mysql", "sqlite", "supabase"], "description": "Database engine"},
                    "connection": {"type": "string", "description": "Connection string (DSN) or env:VAR_NAME"},
                    "query": {"type": "string", "description": "SQL query to execute"},
                    "params": {"type": "array", "description": "Query parameters", "items": {"type": "string"}, "default": []}
                },
                "required": ["engine", "connection", "query"]
            }
        )
        async def db_query(args: Dict[str, Any]) -> Dict[str, Any]:
            engine = DatabaseEngine(args["engine"])
            dsn = self._resolve_connection(args["connection"])
            query = args["query"]
            params = args.get("params", [])
            
            try:
                async with self._get_connection(engine, dsn) as conn:
                    result = await self._execute_query(engine, conn, query, params)
                    return result
            except Exception as e:
                self._logger.error(f"Query error: {e}")
                return {"error": str(e), "columns": [], "rows": [], "row_count": 0}
        
        @self.tool(
            "db_schema",
            "Get database schema (tables and columns)",
            {
                "type": "object",
                "properties": {
                    "engine": {"type": "string", "enum": ["postgres", "mysql", "sqlite", "supabase"], "description": "Database engine"},
                    "connection": {"type": "string", "description": "Connection string (DSN) or env:VAR_NAME"}
                },
                "required": ["engine", "connection"]
            }
        )
        async def db_schema(args: Dict[str, Any]) -> Dict[str, Any]:
            engine = DatabaseEngine(args["engine"])
            dsn = self._resolve_connection(args["connection"])
            
            try:
                async with self._get_connection(engine, dsn) as conn:
                    tables = await self._get_schema(engine, conn)
                    return {"tables": tables}
            except Exception as e:
                self._logger.error(f"Schema error: {e}")
                return {"error": str(e), "tables": []}
        
        @self.tool(
            "db_transaction",
            "Execute multiple queries in a transaction (atomic)",
            {
                "type": "object",
                "properties": {
                    "engine": {"type": "string", "enum": ["postgres", "mysql", "sqlite", "supabase"], "description": "Database engine"},
                    "connection": {"type": "string", "description": "Connection string (DSN) or env:VAR_NAME"},
                    "queries": {
                        "type": "array",
                        "description": "Array of query objects with 'query' and optional 'params'",
                        "items": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string"},
                                "params": {"type": "array", "items": {"type": "string"}, "default": []}
                            },
                            "required": ["query"]
                        }
                    }
                },
                "required": ["engine", "connection", "queries"]
            }
        )
        async def db_transaction(args: Dict[str, Any]) -> Dict[str, Any]:
            engine = DatabaseEngine(args["engine"])
            dsn = self._resolve_connection(args["connection"])
            queries = args["queries"]
            
            if not queries:
                return {"error": "No queries provided", "results": []}
            
            results = []
            
            try:
                if engine == DatabaseEngine.POSTGRES or engine == DatabaseEngine.SUPABASE:
                    import psycopg_pool
                    pool = await self.pool_manager.get_pool(engine, dsn, self.default_pool_config)
                    async with pool.connection() as conn:
                        async with conn.transaction():
                            for q in queries:
                                result = await self._execute_query(engine, conn, q["query"], q.get("params", []))
                                results.append(result)
                
                elif engine == DatabaseEngine.MYSQL:
                    pool = await self.pool_manager.get_pool(engine, dsn, self.default_pool_config)
                    async with pool.acquire() as conn:
                        await conn.begin()
                        try:
                            for q in queries:
                                result = await self._execute_query(engine, conn, q["query"], q.get("params", []))
                                results.append(result)
                            await conn.commit()
                        except Exception:
                            await conn.rollback()
                            raise
                
                elif engine == DatabaseEngine.SQLITE:
                    pool = await self.pool_manager.get_pool(engine, dsn, self.default_pool_config)
                    conn = await pool.acquire()
                    try:
                        await conn.execute("BEGIN")
                        for q in queries:
                            result = await self._execute_query(engine, conn, q["query"], q.get("params", []))
                            results.append(result)
                        await conn.execute("COMMIT")
                    except Exception:
                        await conn.execute("ROLLBACK")
                        raise
                    finally:
                        await pool.release(conn)
                
                return {"results": results}
            
            except Exception as e:
                self._logger.error(f"Transaction error: {e}")
                return {"error": str(e), "results": results}
        
        @self.tool(
            "db_pool_status",
            "Get connection pool status",
            {"type": "object", "properties": {}}
        )
        async def db_pool_status(args: Dict[str, Any]) -> Dict[str, Any]:
            pools_info = []
            for key, pool_info in self.pool_manager._pools.items():
                pools_info.append({
                    "key": key,
                    "engine": pool_info.engine.value,
                    "created_at": pool_info.created_at,
                    "in_use": pool_info.in_use,
                })
            
            return {
                "active_pools": len(self.pool_manager._pools),
                "pools": pools_info,
                "default_config": {
                    "min_size": self.default_pool_config.min_size,
                    "max_size": self.default_pool_config.max_size,
                    "timeout": self.default_pool_config.timeout,
                    "command_timeout": self.default_pool_config.command_timeout,
                }
            }
    
    async def register_resources(self):
        @self.resource("db://engines", "engines", "Supported database engines", "application/json")
        async def engines_resource(args):
            import json
            engines = []
            for engine in DatabaseEngine:
                engines.append({
                    "name": engine.value,
                    "driver": {
                        DatabaseEngine.POSTGRES: "psycopg",
                        DatabaseEngine.MYSQL: "aiomysql",
                        DatabaseEngine.SQLITE: "aiosqlite",
                        DatabaseEngine.SUPABASE: "psycopg (PostgreSQL protocol)",
                    }[engine],
                })
            return json.dumps({"engines": engines}, indent=2)
        
        @self.resource("db://pools", "pools", "Active connection pools", "application/json")
        async def pools_resource(args):
            import json
            pools_info = []
            for key, pool_info in self.pool_manager._pools.items():
                pools_info.append({
                    "key": key,
                    "engine": pool_info.engine.value,
                    "created_at": pool_info.created_at,
                    "in_use": pool_info.in_use,
                })
            return json.dumps({"pools": pools_info}, indent=2)
    
    async def shutdown(self):
        await self.pool_manager.close_all()
        await super().shutdown()


async def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8012)
    args = parser.parse_args()
    
    config = {}
    # Can be extended with config file support
    
    server = DatabaseMCPServer(
        name="database-server",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port,
        config=config
    )
    
    await run_server(server)


if __name__ == "__main__":
    asyncio.run(main())