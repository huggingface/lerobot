"""Lambda0 policy configuration; heavy components load through the policy factory."""

from .configuration_lambda0 import Lambda0Config

# Modeling and processor symbols load lazily from their respective modules.
__all__ = ["Lambda0Config"]
