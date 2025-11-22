Tests for model_serving01
=========================

Purpose
-------
This document explains what the test suite in this folder covers, how to run it locally
and a few implementation notes important for maintaining the tests.

Running the tests
-----------------
Activate the project virtual environment and run pytest from the repository root:

PowerShell (from project root):

    .\diabetes-venv\Scripts\Activate.ps1
    python -m pytest -q

Notes: using `python -m pytest` ensures pytest runs with the same interpreter as `python`.

What the tests cover
--------------------
- `test_main.py` — basic healthcheck and behavior for missing model requests.
- `test_api.py` — integration tests for the `/predict/{model_name}` endpoint:
  - successful prediction (uses `app.dependency_overrides` to inject a dummy model)
  - model prediction failure (dummy model raises) → expects 500
  - invalid payload structure → expects 422
- `test_utils.py` — unit tests for `convert_input` and `get_interpretation`.
- `test_model_loader.py` — tests for the model loader:
  - loads temporary pickled models
  - missing model name / missing file behavior
  - caching behaviour (ensures `lru_cache` prevents repeated loads)
- `test_middleware_logging.py` — verifies the request middleware logs incoming and completed messages.

Important implementation notes
------------------------------
- Tests use `app.dependency_overrides` (FastAPI) to replace the model-loading dependency used by routes.
  This is the recommended way to control dependencies in FastAPI tests.
- Tests which create temporary pickle files put pickleable classes at module scope so they can be
  serialized and loaded back by the loader.
- Your app logger attaches handlers and sets `propagate = False`. That prevents pytest's `caplog`
  helper from capturing logs; middleware log tests attach a temporary Handler directly to the `app`
  logger to capture emitted records.
- The suite intentionally avoids relying on committed model artifacts; it uses temporary pickles or
  dependency overrides to keep tests fast and deterministic.

Warnings and notes
------------------
- Pydantic v2 deprecation warnings are visible in the test output: the project currently uses the older
  `class Config:` pattern with `schema_extra`. Consider migrating to `ConfigDict` (`model_config`) to
  remove the warnings when you have time.
- There are small debug scripts in the repo (`debug_post.py` and `debug_override.py`). They were used
  during test development; you can remove them before committing if you prefer a cleaner repo.

If you want a short commit message
---------------------------------
I recommend a concise message such as:

    test: add test suite and test documentation

That is short and follows the `test:` conventional prefix. Put detailed rationale and full
explanations in this `tests/test.md` or in the PR description if you create one later.

Maintainer tips
---------------
- When adding more tests, keep them focused and prefer `app.dependency_overrides` for integration tests.
- If you add tests that require external services, prefer mocking or use fixtures that spin up test doubles.
