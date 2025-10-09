import logging
import sys


def setup_logging(debug: bool = False):
    """Configures the root logger for the application."""
    log_level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        # --- Add module name for better traceability ---
        format="%(asctime)s [%(levelname)s] [%(module)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )
