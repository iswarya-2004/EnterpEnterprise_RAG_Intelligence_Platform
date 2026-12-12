"""SQLAlchemy Core table definitions mirroring the migrations (migrations are the source of
truth; these only describe columns the code reads and writes). Core rather than ORM: the
retrieval queries are hand-written SQL anyway, and rows are plain mappings."""

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    Table,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

metadata = MetaData()

# The vector size is enforced by the database column (vector(384) in migration 0002), not
# here, so an experiment database can hold a different model's vectors (Phase 3.5).

documents = Table(
    "documents",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()),
    Column("title", Text, nullable=False),
    Column("filename", Text, nullable=False),
    Column("content_type", Text, nullable=False),
    Column("size_bytes", BigInteger, nullable=False),
    Column("sha256", Text, nullable=False),
    Column("storage_path", Text, nullable=False),
    Column("access_group", Text, nullable=False),
    Column("owner_id", UUID(as_uuid=True)),
    Column("status", Text, nullable=False, server_default="queued"),
    Column("error", Text),
    Column("page_count", Integer),
    Column("chunk_count", Integer),
    Column("chunking", Text, nullable=False),
    Column("embed_model", Text, nullable=False),
    Column("flags", JSONB, nullable=False, server_default="[]"),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), server_default=func.now()),
)

chunks = Table(
    "chunks",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column("document_id", UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE")),
    Column("access_group", Text, nullable=False),
    Column("chunk_index", Integer, nullable=False),
    Column("chunk_key", Text, nullable=False),
    Column("page", Integer),
    Column("page_end", Integer),
    Column("section", Text),
    Column("content", Text, nullable=False),
    Column("token_count", Integer, nullable=False),
    Column("metadata", JSONB, nullable=False),
    Column("embedding", Vector(), nullable=False),
)

users = Table(
    "users",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()),
    Column("email", Text, nullable=False, unique=True),
    Column("password_hash", Text, nullable=False),
    Column("role", Text, nullable=False),
    Column("access_groups", ARRAY(Text), nullable=False, server_default="{}"),
    Column("is_active", Boolean, nullable=False, server_default="true"),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), server_default=func.now()),
)

conversations = Table(
    "conversations",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()),
    Column("owner_id", UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE")),
    Column("access_groups", ARRAY(Text), nullable=False),
    Column("title", Text, nullable=False),
    Column("summary", Text, nullable=False, server_default=""),
    Column("summarized_turns", Integer, nullable=False, server_default="0"),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), server_default=func.now()),
)

messages = Table(
    "messages",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column(
        "conversation_id",
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("turn", Integer, nullable=False),
    Column("role", Text, nullable=False),
    Column("content", Text, nullable=False),
    Column("verdict", Text),
    Column("citations", JSONB, nullable=False, server_default="[]"),
    Column("meta", JSONB, nullable=False, server_default="{}"),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)
