from typing import Callable, Dict
REGISTRY: Dict[str, Callable[..., str]] = {}
def register(name: str, fn: Callable[..., str]): REGISTRY[name] = fn
def get(name: str):
    if name not in REGISTRY:
        raise KeyError(f"Model '{name}' not registered")
    return REGISTRY[name]
def _echo(prompt: str, **kw) -> str:
    import json; return json.dumps({'answer':'ECHO','preview':prompt[:60]})
register('echo', _echo)
