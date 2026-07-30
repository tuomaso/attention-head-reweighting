from __future__ import annotations

import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge


class BitFitLayer(nn.Module, BaseTunerLayer):
    """
    Wraps a module and makes only its bias parameter trainable (per adapter).
    """

    adapter_layer_names = ("bitfit_biases",)

    def __init__(self, base_layer: nn.Module, adapter_name: str):
        super().__init__()
        self.base_layer = base_layer
        self.bitfit_biases = nn.ParameterDict({})
        self._active_adapter = adapter_name
        self.merged_adapters = []
        self.update_layer(base_layer, adapter_name)

    def update_layer(self, layer: nn.Module, adapter_name: str):
        weight = getattr(layer, "weight", None)
        device = weight.device if weight is not None else torch.device("cpu")
        dtype = weight.dtype if weight is not None else torch.float32
        bias_shape = self._infer_bias_shape(layer)
        if layer.bias is not None:
            init = layer.bias.data.clone().to(device=device, dtype=dtype)
        else:
            init = torch.zeros(bias_shape, device=device, dtype=dtype)
        self.bitfit_biases[adapter_name] = nn.Parameter(init)

    def _infer_bias_shape(self, layer: nn.Module) -> int:
        if hasattr(layer, "out_features"):
            return layer.out_features
        if hasattr(layer, "normalized_shape"):
            return layer.normalized_shape[-1]
        if hasattr(layer, "num_features"):
            return layer.num_features
        raise ValueError(f"Cannot infer bias shape for layer {type(layer)}")

    def enable_adapters(self, enabled: bool) -> None:
        if enabled:
            self.set_adapter(self.active_adapters)
            self._disable_adapters = False
        else:
            if self.merged:
                self.unmerge()
            for layer_name in self.adapter_layer_names:
                layer = getattr(self, layer_name)
                layer.requires_grad_(False)
            self._disable_adapters = True

    def merge(self, adapter_names: Optional[list[str]] = None, safe_merge: bool = False):
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            return

        if len(adapter_names) > 1:
            raise ValueError(
                f"Trying to merge {len(adapter_names)} adapters, but BitFit does not allow merging more than one adapter at a time."
            )
        merged_adapters = set(self.merged_adapters)
        if merged_adapters:
            warnings.warn(f"Already merged with {merged_adapters}. Unmerging first.")
            self.unmerge()

        adapter_name = adapter_names[0]
        # Write the adapter bias into the base layer
        if self.base_layer.bias is not None:
            self._original_bias = self.base_layer.bias.data.clone()
            self.base_layer.bias.data.copy_(self.bitfit_biases[adapter_name].data)
        else:
            self._original_bias = None
            self.base_layer.bias = nn.Parameter(self.bitfit_biases[adapter_name].data.clone())
        self.merged_adapters.append(adapter_name)

    def unmerge(self):
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        merged_name = self.merged_adapters.pop()
        if self._original_bias is not None:
            self.base_layer.bias.data.copy_(self._original_bias)
        else:
            self.base_layer.bias = None
        self._original_bias = None
        # Restore adapter bias from base layer state (it was already there before merging)
        _ = merged_name  # noqa: F841

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
        else:
            if len(self.active_adapters) != 1:
                raise ValueError(
                    f"BitFit does not support inference with {len(self.active_adapters)} adapters simultaneously."
                )
            active_adapter = self.active_adapters[0]
            bias = self.bitfit_biases[active_adapter]
            if isinstance(self.base_layer, nn.Linear):
                result = F.linear(x, self.base_layer.weight, bias)
            else:
                # Run without original bias, then add adapter bias
                original_bias = self.base_layer.bias
                self.base_layer.bias = None
                result = self.base_layer(x, *args, **kwargs)
                self.base_layer.bias = original_bias
                result = result + bias
        return result

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "bitfit." + rep
