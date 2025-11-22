import logging

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_middleware_logs_request_and_completion(caplog):
    # Our app logger attaches handlers and sets propagate=False which prevents
    # pytest's `caplog` from seeing records through the root logger. For a
    # reliable capture we attach a temporary handler directly to the `app`
    # logger and inspect the emitted records.
    class ListHandler(logging.Handler):
        def __init__(self):
            super().__init__()
            self.records = []

        def emit(self, record):
            self.records.append(record)

    handler = ListHandler()
    logger = logging.getLogger("app")
    logger.addHandler(handler)

    try:
        r = client.get("/")
        assert r.status_code == 200
    finally:
        logger.removeHandler(handler)

    messages = [rec.getMessage() for rec in handler.records]
    assert any("Incoming request" in m for m in messages), "Incoming request not logged"
    assert any("Completed" in m for m in messages), "Completed request not logged"
