from fastapi.testclient import TestClient
from backend.main import app
c = TestClient(app)
def test_health():
    r = c.get("/api/health")
    assert r.status_code == 200
