"""
logger.py
---------
Configures the application-wide logging system.

Design decisions:
- One logger per module (standard Python pattern), all feeding into
  the root 'finance_ai' logger configured here.
- Dual output: console (INFO+) for interactive use, file (DEBUG+)
  for operational diagnostics and post-mortem analysis.
- Timestamped format matches industry standard log aggregators
  (Datadog, CloudWatch, Splunk) so this pattern transfers directly
  to production cloud deployments.
- Called once at application startup via setup_logging(). All other
  modules call get_logger(__name__) to get a named child logger.

C# equivalent: Microsoft.Extensions.Logging with dual providers
(Console + File), configured in Program.cs at startup.
"""

import logging
import sys
from pathlib import Path


# The single root logger name for the entire application.
# Child loggers (finance_ai.data, finance_ai.models, etc.) inherit
# this configuration automatically via Python's logger hierarchy.
_ROOT_LOGGER_NAME = "finance_ai"

# Timestamp format: 2026-06-15 14:32:01,123 [INFO ] finance_ai.data - message
_LOG_FORMAT = "%(asctime)s [%(levelname)-5s] %(name)s - %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(log_file: str = "logs/app.log", level: int = logging.DEBUG) -> None:
    """
    Initialise the root logger with console and file handlers.

    Must be called exactly once, at application entry point, before
    any other module imports get_logger(). Safe to call multiple times
    (subsequent calls are no-ops if handlers are already attached).

    Args:
        log_file: Path to the log file. Created automatically if
                  the parent directory exists.
        level:    Minimum severity written to the log file.
                  Console handler always uses INFO regardless.
    """
    root_logger = logging.getLogger(_ROOT_LOGGER_NAME)

    # Guard: if handlers already exist, logging is already configured.
    # Prevents duplicate log entries if setup_logging() is called twice.
    if root_logger.handlers:
        return

    root_logger.setLevel(logging.DEBUG)  # capture everything; handlers filter

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # ── Console handler (INFO and above) ─────────────────────────────
    # Uses stdout so log output can be piped cleanly in scripts.
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # ── File handler (DEBUG and above) ───────────────────────────────
    # 'a' mode appends across runs — preserves history.
    # Ensure the logs/ directory exists; fail loudly if it can't be created.
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    root_logger.info("Logging initialised — file: %s", log_path.resolve())


def get_logger(module_name: str) -> logging.Logger:
    """
    Return a named child logger for a specific module.

    Usage in every other module:
        from src.infrastructure.logger import get_logger
        logger = get_logger(__name__)   # e.g. 'finance_ai.data.ingestion'
        logger.info("Loaded %d rows", len(df))

    The child logger name is built by replacing the package prefix so
    log entries show 'finance_ai.data.ingestion' instead of the full
    import path, keeping log files readable.

    Args:
        module_name: Pass __name__ from the calling module.

    Returns:
        logging.Logger: A child logger that inherits the root configuration.
    """
    # Strip the 'src.' prefix from __name__ so log entries read cleanly.
    # 'src.data.ingestion' → 'finance_ai.data.ingestion'
    clean_name = module_name.replace("src.", "").replace(".", ".")
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{clean_name}")
