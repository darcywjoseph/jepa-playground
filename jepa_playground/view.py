"""The local web viewer for a directory of runs.

Usage: python -m jepa_playground.view runs/ [--port 8642] [--no-browser]
"""

from jepa_playground.viewer.server import main

if __name__ == "__main__":
    main()
