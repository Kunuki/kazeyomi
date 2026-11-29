import pytest

from kazeyomi import config, db


@pytest.fixture()
def tmp_db(tmp_path, monkeypatch):
    """Point the thread-local connection at a fresh SQLite file."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.sqlite")
    monkeypatch.setattr(db._local, "conn", None, raising=False)
    conn = db.get_conn()
    yield conn
    conn.close()
    db._local.conn = None
