"""Common code used across all versions of JEPA."""

import logging
import sys


def configure_logging() -> None:
    """Shows the log messages of this package and of the script run as __main__ on stdout, one plain line each.

    A level set on either logger beforehand is kept.
    """

    logging.basicConfig(format="%(message)s", stream=sys.stdout)
    for name in (__name__, "__main__"):
        if logging.getLogger(name).level == logging.NOTSET:
            logging.getLogger(name).setLevel(logging.INFO)
