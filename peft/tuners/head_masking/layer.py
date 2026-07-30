from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge


class HeadMaskingLayer(nn.Module, BaseTunerLayer):
    """Wrap a Multi-Head Attention output projection with a direct per-head scalar mask.

    The forward computes:
        y = W * (a_h ⊙ heads)

    where a_h is the learned mask vector (length num_heads). Unlike AHR's (1 + a_h),
    using a_h directly means L1/L2 regularization drives values toward zero, pruning heads.
    """

    adapter_layer_names = ("head_masking",)

    def __init__(self, base_layer: nn.Module, adapter_name: str, num_heads: int, head_dim: int, init_value: float):
        super().__init__()
        self.base_layer = base_layer
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.head_masking = nn.ParameterDict({})
        self._active_adapter = adapter_name
        self._disable_adapters = False
        self.merged_adapters = []
        self.update_layer(adapter_name, init_value)

    def update_layer(self, adapter_name: str, init_value: float):
        if adapter_name not in self.head_masking:
            if len(self.head_masking) > 0:
                ref_param = next(iter(self.head_masking.values()))
                device = ref_param.device
                dtype = ref_param.dtype
            else:
                base_weight = getattr(self.base_layer, "weight", None)
                if base_weight is not None:
                    device = base_weight.device
                    dtype = base_weight.dtype
                else:
                    device = torch.device("cpu")
                    dtype = torch.get_default_dtype()
            param = nn.Parameter(
                torch.full((self.num_heads,), float(init_value), device=device, dtype=dtype)
            )
            self.head_masking[adapter_name] = param
        self.set_adapter(self.active_adapters)

    def enable_adapters(self, enabled: bool) -> None:
        self._disable_adapters = not enabled

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None):
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            return
        if len(adapter_names) > 1:
            raise ValueError("HeadMasking does not support merging multiple adapters simultaneously")
        active = adapter_names[0]
        weight = getattr(self.base_layer, "weight", None)
        if weight is None or weight.dim() != 2:
            raise TypeError("HeadMasking merge supports only linear-like modules with 2D weight")
        in_features = weight.shape[1]
        if in_features != self.num_heads * self.head_dim:
            raise ValueError("Input dim mismatch for merging HeadMasking")
        with torch.no_grad():
            scale = self.head_masking[active].repeat_interleave(self.head_dim)
            merged_W = weight.data * scale.unsqueeze(0)
            if safe_merge and not torch.isfinite(merged_W).all():
                raise ValueError("NaNs in merged HeadMasking weights")
            weight.data = merged_W
        self.merged_adapters.append(active)

    def unmerge(self):
        if not self.merged:
            return
        active = self.merged_adapters.pop()
        with torch.no_grad():
            weight = getattr(self.base_layer, "weight", None)
            if weight is not None and weight.dim() == 2:
                scale = self.head_masking[active].repeat_interleave(self.head_dim)
                weight.data = weight.data / scale.unsqueeze(0)

    def forward(self, x: torch.Tensor, *args, **kwargs):
        if self.disable_adapters or not self.active_adapters:
            return self.base_layer(x, *args, **kwargs)
        if self.merged:
            return self.base_layer(x, *args, **kwargs)
        active = self.active_adapters[0]
        if x.shape[-1] != self.num_heads * self.head_dim:
            return self.base_layer(x, *args, **kwargs)
        scale = self.head_masking[active].to(x.dtype).view(1, *(1 for _ in x.shape[1:-1]), self.num_heads, 1)
        new_shape = x.shape[:-1] + (self.num_heads, self.head_dim)
        x_scaled = (x.view(new_shape) * scale).view(x.shape)
        return self.base_layer(x_scaled, *args, **kwargs)

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "head_masking." + rep
