from datetime import datetime, timezone


def utcnow() -> datetime:
    """Naive UTC timestamp (what the SQLite DateTime columns store), without the
    deprecated datetime.utcnow()."""
    return datetime.now(timezone.utc).replace(tzinfo=None)
