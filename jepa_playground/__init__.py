"""Common code used across all versions of JEPA."""

import logging
import sys


def configure_logging() -> None:
    """Shows the log messages of this package and of the script run as __main__ on stdout, one plain line each."""

    logging.basicConfig(format="%(message)s", stream=sys.stdout)
    # only these two at INFO: other libraries keep the default, warnings only.
    for name in (__name__, "__main__"):
        logging.getLogger(name).setLevel(logging.INFO)
