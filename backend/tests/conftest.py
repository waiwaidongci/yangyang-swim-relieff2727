import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Satisfy settings.validate() without touching the real environment file.
os.environ.setdefault("JWT_SECRET", "test-secret-test-secret-test-secret-0123456789")
# The capture HTTP tests run against a scratch database when one is offered;
# otherwise point at a harmless local default (those tests skip themselves).
if os.getenv("TEST_DATABASE_URL"):
    os.environ["DATABASE_URL"] = os.environ["TEST_DATABASE_URL"]
os.environ.setdefault("DATABASE_URL", "postgresql://lab:lab@localhost:5432/lab")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
