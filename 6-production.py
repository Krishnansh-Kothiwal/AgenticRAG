"""Entry point for the upgraded Gemini pipeline; see README.md."""

import sys
from rag.cli import main

if __name__ == "__main__":
    args = sys.argv[1:] or ["ask", "Why does our nightly deploy job run at 03:47 UTC specifically?"]
    raise SystemExit(main(args))
