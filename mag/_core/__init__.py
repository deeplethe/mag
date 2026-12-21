# The pipeline modules, copied from the research code with path constants made configurable (MAG_BASE, MAG_LATE_ADAPTER).
# They import each other by bare name (import judge, import ranker), so this folder goes on sys.path.
import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)
