# Adapted from runwayml/praxis-1-oss at commit ccf2d12, original path praxis/quantization/__init__.py.
"""Optional inference quantization. GPU dependencies load only when used."""

from .nvfp4 import NVFP4RoutedExperts, pack_routed_experts

__all__ = ["NVFP4RoutedExperts", "pack_routed_experts"]
