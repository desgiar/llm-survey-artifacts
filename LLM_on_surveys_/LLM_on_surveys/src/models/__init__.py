from typing import Callable, Dict

# Central registry
REGISTRY: Dict[str, Callable[..., str]] = {}

def register(name: str, fn: Callable[..., str]):
    """Register a model function under a string ID."""
    REGISTRY[name] = fn

def get(name: str) -> Callable[..., str]:
    """Get a model function by ID."""
    if name not in REGISTRY:
        raise KeyError(f"Model '{name}' not registered")
    return REGISTRY[name]

# Fallback echo model (always available)
def _echo(prompt: str, **kw) -> str:
    import json
    return json.dumps({"answer": "ECHO", "preview": prompt[:60]})

register("echo", _echo)
