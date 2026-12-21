"""MAG (Model as RAG): one 4B model does search, judging, ranking and selection; one GPU.

    from mag import Engine
    eng = Engine("path/to/index")              # starts the models on MAG_GPU (or attaches to running ones)
    for event in eng.search("question"):       # agent turns, then ranked lists after each stage, then "done"
        ...
"""
__version__ = "0.1.0"


def __getattr__(name):   # lazy: importing mag does not load torch / vLLM
    if name == "Engine":
        from .engine import Engine
        return Engine
    if name == "Index":
        from .index import Index
        return Index
    if name == "Config":
        from .config import Config
        return Config
    raise AttributeError(name)
