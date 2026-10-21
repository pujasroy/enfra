"""
_paths.py - lets the interlinking app's files find the shared code.
====================================================================
Every file here starts with `import _paths`. It puts these folders on Python's import path:
  ../core      code both apps share (Jev client, site reading, parser, MiniMax client, ...)
  ../map_app   the map logic (topic_maps.py) - this app shows the map too
  this folder
so `import page_types` or `import topic_maps` works from anywhere you run a script.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _d in (os.path.join(_ROOT, "core"), os.path.join(_ROOT, "map_app"), _HERE):
    if _d in sys.path:
        sys.path.remove(_d)
    sys.path.insert(0, _d)          # this folder first, then map_app, then core
