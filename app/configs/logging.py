"""Central logging configuration for the application.

Creates a single parent `app` logger with a rotating file handler and a console
handler. Also routes `uvicorn`, `uvicorn.error` and `uvicorn.access` loggers to
the same handlers so request/uvicorn logs appear in the same outputs.

Usage: from app.configs.logging import logger
"""

import logging
from logging.handlers import RotatingFileHandler
import os
from typing import Tuple

# Get logs directory from env vars or use "logs" as default
LOG_DIR = os.environ.get("LOG_DIR", "logs")
os.makedirs(LOG_DIR, exist_ok=True)


def _make_handlers(log_dir: str) -> Tuple[RotatingFileHandler, logging.StreamHandler]:
	formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

	file_handler = RotatingFileHandler(os.path.join(log_dir, "app.log"), maxBytes=5 * 1024 * 1024, backupCount=3)
	file_handler.setLevel(logging.INFO)
	file_handler.setFormatter(formatter)

	console_handler = logging.StreamHandler()
	console_handler.setLevel(logging.DEBUG)
	console_handler.setFormatter(formatter)

	return file_handler, console_handler


# Create application parent logger
LOG_NAME = os.environ.get("APP_LOGGER_NAME", "app")
logger = logging.getLogger(LOG_NAME)
logger.setLevel(logging.DEBUG)

# Attach handlers only once to avoid duplicate messages on reloads
file_handler, console_handler = _make_handlers(LOG_DIR)
if not logger.handlers:
	logger.addHandler(file_handler)
	logger.addHandler(console_handler)

# Do not propagate from the app logger to the root logger (we control handlers)
logger.propagate = False


# Route uvicorn logs into the same handlers so access and error logs are
# captured together. We replace any existing handlers on those loggers to
# avoid duplicated output when uvicorn applies its own handlers (especially
# in reload/dev mode).
for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
	uvlog = logging.getLogger(name)
	uvlog.setLevel(logging.INFO)
	# replace handlers with our handlers
	uvlog.handlers = []
	uvlog.addHandler(file_handler)
	uvlog.addHandler(console_handler)
	uvlog.propagate = False


# Expose a convenience function if other modules want to reconfigure at runtime
def set_log_level(level: int):
	"""Set level for the app and uvicorn loggers."""
	logger.setLevel(level)
	for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
		logging.getLogger(name).setLevel(level)
