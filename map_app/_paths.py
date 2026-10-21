"""
_paths.py - lets the map app's files find the shared code.
===========================================================
Every file here starts with `import _paths`. It puts ../core (code both apps share: Jev client,
site reading, parser, MiniMax client, ...) and this folder on Python's import path.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (os.path.join(os.path.dirname(_HERE), "core"), _HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
