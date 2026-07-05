"""
Component registry for HASTE architecture modules.
Extensible: new components register via @register decorator.
"""

from typing import Dict, List, Type

_REGISTRIES: Dict[str, Dict[str, Type]] = {
    "encoder": {},
    "accumulator": {},
    "injector": {},
    "position": {},
}


def register(component_type: str, name: str):
    """Decorator to register a component class under a given type and name."""
    if component_type not in _REGISTRIES:
        raise ValueError(
            f"Unknown component type '{component_type}'. "
            f"Valid: {list(_REGISTRIES.keys())}"
        )

    def decorator(cls):
        _REGISTRIES[component_type][name] = cls
        return cls

    return decorator


def build(component_type: str, name: str, **kwargs):
    """Instantiate a registered component by type and name."""
    if component_type not in _REGISTRIES:
        raise ValueError(
            f"Unknown component type '{component_type}'. "
            f"Valid: {list(_REGISTRIES.keys())}"
        )
    registry = _REGISTRIES[component_type]
    if name not in registry:
        raise ValueError(
            f"Unknown {component_type} '{name}'. "
            f"Registered: {list(registry.keys())}"
        )
    return registry[name](**kwargs)


def list_registered(component_type: str) -> List[str]:
    """List all registered names for a component type."""
    if component_type not in _REGISTRIES:
        raise ValueError(
            f"Unknown component type '{component_type}'. "
            f"Valid: {list(_REGISTRIES.keys())}"
        )
    return list(_REGISTRIES[component_type].keys())


def get_class(component_type: str, name: str) -> Type:
    """Get the class (not an instance) for a registered component."""
    return _REGISTRIES[component_type][name]
