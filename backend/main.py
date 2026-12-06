"""Deprecated backend entry point.

The application has one supported HTTP server: :mod:`backend.app`, the Flask
application documented in the project README.  This small compatibility module
keeps ``python backend/main.py`` working without maintaining a second, divergent
FastAPI route tree.
"""
import os
import sys
from pathlib import Path

# Add root directory to python path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app import app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(
        "backend.main is deprecated; starting the supported Flask application "
        f"on http://0.0.0.0:{port}"
    )
    app.run(host="0.0.0.0", port=port, debug=False)
