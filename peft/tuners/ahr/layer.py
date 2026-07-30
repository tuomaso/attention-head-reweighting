from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge


class AHRLayer(nn.Module, BaseTunerLayer):
    """Wrap a Multi-Head Attention output projection adding (1 + a_h) scaling per head.

    This layer assumes the wrapped module is a linear output projection whose input represents the concatenated
    per-head outputs with shape (..., num_heads * head_dim). We insert head-wise scaling before the linear projection
    OR (more simply) after the projection by reshaping the projection's input.

    Implementation detail: For generality we intercept the forward by decomposing the input just prior to calling the
    original projection: y = W [h1 || h2 || ... || hH]. We reshape input to (..., H, D), apply (1 + a) across H, then
    reshape back and call base linear. This keeps W unchanged and only introduces H parameters.
    """

    adapter_layer_names = ("ahr",)

    def __init__(self, base_layer: nn.Module, adapter_name: str, num_heads: int, head_dim: int, init_value: float):
        super().__init__()
        self.base_layer = base_layer
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.ahr = nn.ParameterDict({})  # stores a_h per adapter (vector length H)
        self._active_adapter = adapter_name
        self._disable_adapters = False
        self.merged_adapters = []
        self.update_layer(adapter_name, init_value)

    def update_layer(self, adapter_name: str, init_value: float):
        if adapter_name not in self.ahr:
            # Place new parameter on same device & dtype as base layer (or first existing scaling param)
            if len(self.ahr) > 0:
                ref_param = next(iter(self.ahr.values()))
                device = ref_param.device
                dtype = ref_param.dtype
            else:
                # Fallback to base layer weight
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
            self.ahr[adapter_name] = param
        self.set_adapter(self.active_adapters)

    def enable_adapters(self, enabled: bool) -> None:
        self._disable_adapters = not enabled

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None):
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            return
        if len(adapter_names) > 1:
            raise ValueError("AHR does not support merging multiple adapters simultaneously")
        active = adapter_names[0]
        # To merge we fold scaling into weight: W * diag(rep(ahr)) conceptually. Simpler: materialize a
        # scaled weight and swap. Only valid if base_layer is Linear with in_features = num_heads * head_dim.
        # Accept nn.Linear or linear-like (e.g., GPT-2 Conv1D with weight (out, in))
        weight = getattr(self.base_layer, "weight", None)
        if weight is None or weight.dim() != 2:
            raise TypeError("AHR merge supports only linear-like modules with 2D weight")
        in_features = weight.shape[1]
        if in_features != self.num_heads * self.head_dim:
            raise ValueError("Input dim mismatch for merging AHR")
        with torch.no_grad():
            scale = (1 + self.ahr[active]).repeat_interleave(self.head_dim)
            W = weight.data
            merged_W = W * scale.unsqueeze(0)
            if safe_merge and not torch.isfinite(merged_W).all():
                raise ValueError("NaNs in merged AHR weights")
            weight.data = merged_W
        self.merged_adapters.append(active)

    def unmerge(self):
        if not self.merged:
            return
        # Reconstruct original weight by dividing out scale of last merged adapter
        active = self.merged_adapters.pop()
        with torch.no_grad():
            weight = getattr(self.base_layer, "weight", None)
            if weight is not None and weight.dim() == 2:
                scale = (1 + self.ahr[active]).repeat_interleave(self.head_dim)
                weight.data = weight.data / scale.unsqueeze(0)

    def forward(self, x: torch.Tensor, *args, **kwargs):
        if self.disable_adapters or not self.active_adapters:
            return self.base_layer(x, *args, **kwargs)
        if self.merged:
            return self.base_layer(x, *args, **kwargs)
        # Active adapters (only apply first if multiple specified)
        active = self.active_adapters[0]
        if x.shape[-1] != self.num_heads * self.head_dim:
            # Fallback: cannot reshape; just pass through
            return self.base_layer(x, *args, **kwargs)
        scale = (1 + self.ahr[active]).to(x.dtype).view(1, *(1 for _ in x.shape[1:-1]), self.num_heads, 1)
        new_shape = x.shape[:-1] + (self.num_heads, self.head_dim)
        x_scaled = (x.view(new_shape) * scale).view(x.shape)
        return self.base_layer(x_scaled, *args, **kwargs)

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "ahr." + rep
