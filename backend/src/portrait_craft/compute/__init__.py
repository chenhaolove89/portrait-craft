"""Pluggable compute providers for local, cloud, and hybrid execution."""

from portrait_craft.compute.base import ComputeProvider, ComputeRegistry, HybridComputeProvider
from portrait_craft.compute.cloud_provider import (
    CloudComputeProvider,
    CloudProviderError,
    CloudProviderNotConfiguredError,
)
from portrait_craft.compute.local_provider import LocalComputeProvider, LocalModelHooks

__all__ = [
    "CloudComputeProvider",
    "CloudProviderError",
    "CloudProviderNotConfiguredError",
    "ComputeProvider",
    "ComputeRegistry",
    "HybridComputeProvider",
    "LocalComputeProvider",
    "LocalModelHooks",
]
