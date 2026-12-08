"""PostgreSQL connection pool and pgvector registration."""

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from pgvector.psycopg import register_vector
import psycopg
from psycopg_pool import ConnectionPool

from app.config import get_settings

logger = logging.getLogger(__name__)


def _configure_connection(conn: psycopg.Connection) -> None:
    """Register pgvector adapter on each new pooled connection."""
    register_vector(conn)


class DatabaseManager:
    """Manages a psycopg connection pool and schema initialization."""

    def __init__(self, database_url: str | None = None) -> None:
        self._database_url = database_url or get_settings().database_url
        self._pool: ConnectionPool | None = None

    def open(self) -> None:
        """Open the connection pool if not already open."""
        if self._pool is not None:
            return
        if not self._database_url:
            raise ValueError("DATABASE_URL is not configured.")
        self._pool = ConnectionPool(
            conninfo=self._database_url,
            min_size=1,
            max_size=10,
            max_idle=120.0,
            max_lifetime=1800.0,
            check=ConnectionPool.check_connection,
            kwargs={
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 3,
            },
            configure=_configure_connection,
            open=True,
        )
        logger.info("PostgreSQL connection pool opened.")

    def close(self) -> None:
        """Close the connection pool."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None
            logger.info("PostgreSQL connection pool closed.")

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        """Yield a pooled connection."""
        if self._pool is None:
            self.open()
        assert self._pool is not None
        with self._pool.connection() as conn:
            yield conn

    def run_migration(self, migration_path: Path | None = None) -> None:
        """Execute the idempotent SQL migration script."""
        sql_path = migration_path or (
            Path(__file__).resolve().parents[2] / "db" / "migrations" / "001_init.sql"
        )
        sql = sql_path.read_text(encoding="utf-8")
        with self.connection() as conn:
            with conn.transaction():
                conn.execute(sql)
        logger.info("Applied database migration: %s", sql_path.name)

