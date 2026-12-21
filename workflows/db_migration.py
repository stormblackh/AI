"""
P19-T7: DB Migrations
Alembic/Django migrations - Generate, apply, rollback, seed data, version tracking.
"""

import logging
import os
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

# Perbaikan v11: alembic opsional (degradasi anggun bila tidak terpasang).
try:
    from alembic import command as alembic_command
    from alembic.config import Config as AlembicConfig
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from alembic.script import ScriptDirectory
except ImportError:  # pragma: no cover
    alembic_command = None
    AlembicConfig = MigrationContext = Operations = ScriptDirectory = None

logger = logging.getLogger(__name__)


class MigrationBackend(str, Enum):
    """Migration backend types."""
    ALEMBIC = "alembic"
    DJANGO = "django"
    CUSTOM = "custom"


class MigrationDirection(str, Enum):
    """Migration direction."""
    UPGRADE = "upgrade"
    DOWNGRADE = "downgrade"


@dataclass
class MigrationInfo:
    """Migration information."""
    version: str
    name: str
    description: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)
    applied_at: Optional[datetime] = None
    checksum: Optional[str] = None
    backend: MigrationBackend = MigrationBackend.ALEMBIC


@dataclass
class SeedData:
    """Seed data for database."""
    table: str
    data: List[Dict[str, Any]]
    truncate_first: bool = False
    upsert: bool = False
    conflict_columns: List[str] = field(default_factory=list)


@dataclass
class MigrationResult:
    """Result of migration operation."""
    success: bool
    version: Optional[str] = None
    message: str = ""
    error: Optional[str] = None
    migrations_applied: List[str] = field(default_factory=list)
    migrations_rolled_back: List[str] = field(default_factory=list)


class MigrationBackendBase(ABC):
    """Abstract migration backend."""

    @abstractmethod
    async def initialize(self, config: Dict[str, Any]) -> bool:
        """Initialize migration environment."""
        pass

    @abstractmethod
    async def create_migration(self, name: str, message: str = "", autogenerate: bool = True) -> MigrationInfo:
        """Create new migration."""
        pass

    @abstractmethod
    async def apply(self, version: Optional[str] = None) -> MigrationResult:
        """Apply migrations."""
        pass

    @abstractmethod
    async def rollback(self, version: str) -> MigrationResult:
        """Rollback to version."""
        pass

    @abstractmethod
    async def current_version(self) -> Optional[str]:
        """Get current migration version."""
        pass

    @abstractmethod
    async def history(self) -> List[MigrationInfo]:
        """Get migration history."""
        pass

    @abstractmethod
    async def seed(self, seed_data: List[SeedData]) -> MigrationResult:
        """Seed database with data."""
        pass


class AlembicBackend(MigrationBackendBase):
    """Alembic migration backend."""

    def __init__(self):
        self._config: Optional[AlembicConfig] = None
        self._script_dir: Optional[ScriptDirectory] = None
        self._db_url: Optional[str] = None

    async def initialize(self, config: Dict[str, Any]) -> bool:
        """Initialize Alembic configuration."""
        try:
            # Config options
            ini_path = config.get("ini_path", "alembic.ini")
            script_location = config.get("script_location", "migrations")
            self._db_url = config.get("db_url")

            # Create or load config
            if Path(ini_path).exists():
                self._config = AlembicConfig(ini_path)
            else:
                self._config = AlembicConfig()
                self._config.set_main_option("script_location", script_location)
                if self._db_url:
                    self._config.set_main_option("sqlalchemy.url", self._db_url)

            # Set script location
            self._config.set_main_option("script_location", script_location)

            # Create script directory
            self._script_dir = ScriptDirectory.from_config(self._config)

            # Ensure migrations directory exists
            migrations_path = Path(script_location)
            migrations_path.mkdir(parents=True, exist_ok=True)

            # Create env.py if not exists
            env_py = migrations_path / "env.py"
            if not env_py.exists():
                self._create_env_py(migrations_path)

            # Create script.py.mako if not exists
            script_mako = migrations_path / "script.py.mako"
            if not script_mako.exists():
                self._create_script_mako(migrations_path)

            logger.info(f"Alembic initialized: {script_location}")
            return True

        except Exception as e:
            logger.error(f"Alembic initialization failed: {e}")
            return False

    def _create_env_py(self, migrations_path: Path) -> None:
        """Create env.py for Alembic."""
        env_content = '''"""Alembic environment configuration."""
import os
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import models for autogenerate
# from your_models import Base
# target_metadata = Base.metadata

target_metadata = None  # Set to your metadata for autogenerate

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()

def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata
        )

        with context.begin_transaction():
            context.run_migrations()

if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
'''
        env_py = migrations_path / "env.py"
        env_py.write_text(env_content)

    def _create_script_mako(self, migrations_path: Path) -> None:
        """Create script.py.mako template."""
        mako_content = '''"""${message}

Revision ID: ${up_revision}
Revises: ${down_revision | comma,n}
Create Date: ${create_date}

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = ${repr(up_revision)}
down_revision: Union[str, None] = ${repr(down_revision)}
branch_labels: Union[str, Sequence[str], None] = ${repr(branch_labels)}
depends_on: Union[str, Sequence[str], None] = ${repr(depends_on)}


def upgrade() -> None:
    ${upgrades if upgrades else "pass"}


def downgrade() -> None:
    ${downgrades if downgrades else "pass"}
'''
        script_mako = migrations_path / "script.py.mako"
        script_mako.write_text(mako_content)

    async def create_migration(self, name: str, message: str = "", autogenerate: bool = True) -> MigrationInfo:
        """Create new migration."""
        if not self._config:
            raise RuntimeError("Alembic not initialized")

        try:
            # Generate migration
            alembic_command.revision(
                self._config,
                message=message or name,
                autogenerate=autogenerate,
                head="head"
            )

            # Get the latest migration
            revisions = self._script_dir.get_revisions("head")
            if revisions:
                rev = revisions[0]
                return MigrationInfo(
                    version=rev.revision,
                    name=name,
                    description=message or rev.doc or "",
                    backend=MigrationBackend.ALEMBIC
                )

            raise RuntimeError("Failed to create migration")

        except Exception as e:
            logger.error(f"Create migration failed: {e}")
            raise

    async def apply(self, version: Optional[str] = None) -> MigrationResult:
        """Apply migrations."""
        if not self._config:
            raise RuntimeError("Alembic not initialized")

        try:
            target = version or "head"
            alembic_command.upgrade(self._config, target)

            # Get applied migrations
            current = await self.current_version()
            return MigrationResult(
                success=True,
                version=current,
                message=f"Migrated to {target}",
                migrations_applied=[current] if current else []
            )

        except Exception as e:
            logger.error(f"Migration apply failed: {e}")
            return MigrationResult(success=False, error=str(e))

    async def rollback(self, version: str) -> MigrationResult:
        """Rollback to version."""
        if not self._config:
            raise RuntimeError("Alembic not initialized")

        try:
            alembic_command.downgrade(self._config, version)

            current = await self.current_version()
            return MigrationResult(
                success=True,
                version=current,
                message=f"Rolled back to {version}",
                migrations_rolled_back=[version]
            )

        except Exception as e:
            logger.error(f"Migration rollback failed: {e}")
            return MigrationResult(success=False, error=str(e))

    async def current_version(self) -> Optional[str]:
        """Get current migration version."""
        if not self._config:
            return None

        try:
            from alembic.runtime.migration import MigrationContext
            from sqlalchemy import create_engine

            if not self._db_url:
                return None

            engine = create_engine(self._db_url)
            with engine.connect() as conn:
                context = MigrationContext.configure(conn)
                return context.get_current_revision()

        except Exception:
            return None

    async def history(self) -> List[MigrationInfo]:
        """Get migration history."""
        if not self._script_dir:
            return []

        migrations = []
        for rev in self._script_dir.walk_revisions():
            migrations.append(MigrationInfo(
                version=rev.revision,
                name=rev.revision,
                description=rev.doc or "",
                backend=MigrationBackend.ALEMBIC
            ))

        return list(reversed(migrations))

    async def seed(self, seed_data: List[SeedData]) -> MigrationResult:
        """Seed database using raw SQL."""
        if not self._db_url:
            return MigrationResult(success=False, error="No database URL configured")

        try:
            from sqlalchemy import create_engine, text

            engine = create_engine(self._db_url)
            with engine.connect() as conn:
                for seed in seed_data:
                    if seed.truncate_first:
                        conn.execute(text(f"TRUNCATE TABLE {seed.table} RESTART IDENTITY CASCADE"))

                    if seed.data:
                        columns = list(seed.data[0].keys())
                        placeholders = ", ".join([f":{c}" for c in columns])
                        cols = ", ".join(columns)

                        if seed.upsert and seed.conflict_columns:
                            conflict = ", ".join(seed.conflict_columns)
                            updates = ", ".join([f"{c} = EXCLUDED.{c}" for c in columns if c not in seed.conflict_columns])
                            sql = f"INSERT INTO {seed.table} ({cols}) VALUES ({placeholders}) ON CONFLICT ({conflict}) DO UPDATE SET {updates}"
                        else:
                            sql = f"INSERT INTO {seed.table} ({cols}) VALUES ({placeholders})"

                        for row in seed.data:
                            conn.execute(text(sql), row)

                conn.commit()

            return MigrationResult(success=True, message=f"Seeded {len(seed_data)} tables")

        except Exception as e:
            logger.error(f"Seed failed: {e}")
            return MigrationResult(success=False, error=str(e))

    def get_config(self) -> Optional[AlembicConfig]:
        """Get Alembic config."""
        return self._config

    def get_script_directory(self) -> Optional[ScriptDirectory]:
        """Get script directory."""
        return self._script_dir

    def stamp(self, version: str) -> None:
        """Stamp database with version without running migrations."""
        if self._config:
            alembic_command.stamp(self._config, version)

    def revision(self, message: str, autogenerate: bool = False) -> str:
        """Create revision manually."""
        if self._config:
            alembic_command.revision(self._config, message=message, autogenerate=autogenerate)
            # Return latest revision
            revisions = self._script_dir.get_revisions("head")
            if revisions:
                return revisions[0].revision
        return ""


class DjangoBackend(MigrationBackendBase):
    """Django migration backend."""

    def __init__(self):
        self._settings_module: Optional[str] = None
        self._apps: List[str] = []

    async def initialize(self, config: Dict[str, Any]) -> bool:
        """Initialize Django."""
        try:
            self._settings_module = config.get("settings_module")
            self._apps = config.get("apps", [])

            if self._settings_module:
                os.environ.setdefault("DJANGO_SETTINGS_MODULE", self._settings_module)

            import django
            django.setup()

            logger.info("Django initialized")
            return True

        except Exception as e:
            logger.error(f"Django initialization failed: {e}")
            return False

    async def create_migration(self, name: str, message: str = "", autogenerate: bool = True) -> MigrationInfo:
        """Create Django migration."""
        try:
            from django.core.management import call_command

            # Make migrations
            call_command("makemigrations", *self._apps, name=name, dry_run=False)

            # Get latest migration
            from django.db.migrations.loader import MigrationLoader
            from django.db import connection

            loader = MigrationLoader(connection)
            leaf_nodes = loader.leaf_nodes()

            if leaf_nodes:
                app, migration_name = leaf_nodes[0]
                return MigrationInfo(
                    version=f"{app}.{migration_name}",
                    name=name,
                    description=message,
                    backend=MigrationBackend.DJANGO
                )

            raise RuntimeError("No migration created")

        except Exception as e:
            logger.error(f"Django create migration failed: {e}")
            raise

    async def apply(self, version: Optional[str] = None) -> MigrationResult:
        """Apply Django migrations."""
        try:
            from django.core.management import call_command

            if version:
                # Parse app.migration format
                if "." in version:
                    app, migration = version.split(".", 1)
                    call_command("migrate", app, migration)
                else:
                    call_command("migrate", version)
            else:
                call_command("migrate")

            return MigrationResult(success=True, message="Migrations applied")

        except Exception as e:
            logger.error(f"Django apply failed: {e}")
            return MigrationResult(success=False, error=str(e))

    async def rollback(self, version: str) -> MigrationResult:
        """Rollback Django migrations."""
        try:
            from django.core.management import call_command

            if "." in version:
                app, migration = version.split(".", 1)
                call_command("migrate", app, migration)
            else:
                call_command("migrate", version)

            return MigrationResult(success=True, message=f"Rolled back to {version}")

        except Exception as e:
            logger.error(f"Django rollback failed: {e}")
            return MigrationResult(success=False, error=str(e))

    async def current_version(self) -> Optional[str]:
        """Get current migration version."""
        try:
            from django.db.migrations.loader import MigrationLoader
            from django.db import connection

            loader = MigrationLoader(connection)
            applied = loader.applied_migrations

            if applied:
                # Return last applied
                return sorted(applied)[-1]

            return None

        except Exception:
            return None

    async def history(self) -> List[MigrationInfo]:
        """Get migration history."""
        try:
            from django.db.migrations.loader import MigrationLoader
            from django.db import connection

            loader = MigrationLoader(connection)
            migrations = []

            for (app, name), migration in loader.disk_migrations.items():
                migrations.append(MigrationInfo(
                    version=f"{app}.{name}",
                    name=name,
                    description="",
                    backend=MigrationBackend.DJANGO
                ))

            return sorted(migrations, key=lambda m: m.version)

        except Exception:
            return []

    async def seed(self, seed_data: List[SeedData]) -> MigrationResult:
        """Seed using Django fixtures or ORM."""
        try:
            from django.core.management import call_command

            # Create fixture file
            import json
            fixture_data = []

            for seed in seed_data:
                for row in seed.data:
                    fixture_data.append({
                        "model": seed.table,
                        "fields": row
                    })

            fixture_path = Path("seed_data.json")
            fixture_path.write_text(json.dumps(fixture_data, indent=2))

            call_command("loaddata", str(fixture_path))
            fixture_path.unlink()

            return MigrationResult(success=True, message="Seed data loaded")

        except Exception as e:
            logger.error(f"Django seed failed: {e}")
            return MigrationResult(success=False, error=str(e))


class DBMigration:
    """
    Database migration manager supporting Alembic and Django.
    
    Features:
    - Multiple backend support
    - Migration generation, application, rollback
    - Version tracking
    - Data seeding
    - Custom migration operations
    """

    def __init__(
        self,
        backend: MigrationBackend = MigrationBackend.ALEMBIC,
        config: Optional[Dict[str, Any]] = None
    ):
        self.backend_type = backend
        self.config = config or {}
        self._backend: Optional[MigrationBackendBase] = None
        self._initialized = False

    async def initialize(self) -> bool:
        """Initialize migration backend."""
        if self._initialized:
            return True

        if self.backend_type == MigrationBackend.ALEMBIC:
            self._backend = AlembicBackend()
        elif self.backend_type == MigrationBackend.DJANGO:
            self._backend = DjangoBackend()
        else:
            raise ValueError(f"Unsupported backend: {self.backend_type}")

        self._initialized = await self._backend.initialize(self.config)
        return self._initialized

    async def create_migration(
        self,
        name: str,
        message: str = "",
        autogenerate: bool = True
    ) -> MigrationInfo:
        """
        Create new migration.
        
        Args:
            name: Migration name
            message: Description
            autogenerate: Auto-generate from models
            
        Returns:
            MigrationInfo
        """
        if not self._initialized:
            await self.initialize()

        return await self._backend.create_migration(name, message, autogenerate)

    async def apply(self, version: Optional[str] = None) -> MigrationResult:
        """
        Apply migrations.
        
        Args:
            version: Target version (default: head/latest)
            
        Returns:
            MigrationResult
        """
        if not self._initialized:
            await self.initialize()

        return await self._backend.apply(version)

    async def rollback(self, version: str) -> MigrationResult:
        """
        Rollback to version.
        
        Args:
            version: Target version to rollback to
            
        Returns:
            MigrationResult
        """
        if not self._initialized:
            await self.initialize()

        return await self._backend.rollback(version)

    async def current_version(self) -> Optional[str]:
        """Get current migration version."""
        if not self._initialized:
            await self.initialize()

        return await self._backend.current_version()

    async def history(self) -> List[MigrationInfo]:
        """Get migration history."""
        if not self._initialized:
            await self.initialize()

        return await self._backend.history()

    async def seed(self, seed_data: List[SeedData]) -> MigrationResult:
        """
        Seed database with data.
        
        Args:
            seed_data: List of SeedData objects
            
        Returns:
            MigrationResult
        """
        if not self._initialized:
            await self.initialize()

        return await self._backend.seed(seed_data)

    def seed_from_dict(self, data: Dict[str, List[Dict[str, Any]]], **kwargs) -> List[SeedData]:
        """Create SeedData from dictionary."""
        seeds = []
        for table, rows in data.items():
            seeds.append(SeedData(table=table, data=rows, **kwargs))
        return seeds

    async def seed_from_file(self, file_path: Union[str, Path], format: str = "json") -> MigrationResult:
        """Seed from file (JSON, CSV, YAML)."""
        path = Path(file_path)
        if not path.exists():
            return MigrationResult(success=False, error=f"File not found: {path}")

        if format == "json":
            import json
            data = json.loads(path.read_text())
        elif format == "yaml":
            import yaml
            data = yaml.safe_load(path.read_text())
        elif format == "csv":
            import csv
            data = {}
            with open(path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    table = row.pop("_table", "unknown")
                    if table not in data:
                        data[table] = []
                    data[table].append(row)
        else:
            return MigrationResult(success=False, error=f"Unsupported format: {format}")

        seeds = self.seed_from_dict(data)
        return await self.seed(seeds)

    # Backend-specific methods (Alembic)

    def alembic_stamp(self, version: str) -> None:
        """Stamp database version (Alembic only)."""
        if isinstance(self._backend, AlembicBackend):
            self._backend.stamp(version)
        else:
            raise RuntimeError("Not using Alembic backend")

    def alembic_revision(self, message: str, autogenerate: bool = False) -> str:
        """Create revision (Alembic only)."""
        if isinstance(self._backend, AlembicBackend):
            return self._backend.revision(message, autogenerate)
        else:
            raise RuntimeError("Not using Alembic backend")

    def alembic_get_config(self) -> Optional[AlembicConfig]:
        """Get Alembic config."""
        if isinstance(self._backend, AlembicBackend):
            return self._backend.get_config()
        return None

    def alembic_get_script_dir(self) -> Optional[ScriptDirectory]:
        """Get Alembic script directory."""
        if isinstance(self._backend, AlembicBackend):
            return self._backend.get_script_directory()
        return None


# Convenience functions

async def create_alembic_migrations(
    db_url: str,
    migrations_dir: str = "migrations",
    ini_path: str = "alembic.ini"
) -> DBMigration:
    """Create and initialize Alembic migrations."""
    config = {
        "db_url": db_url,
        "script_location": migrations_dir,
        "ini_path": ini_path
    }
    migration = DBMigration(MigrationBackend.ALEMBIC, config)
    await migration.initialize()
    return migration


async def create_django_migrations(
    settings_module: str,
    apps: List[str] = None
) -> DBMigration:
    """Create and initialize Django migrations."""
    config = {
        "settings_module": settings_module,
        "apps": apps or []
    }
    migration = DBMigration(MigrationBackend.DJANGO, config)
    await migration.initialize()
    return migration