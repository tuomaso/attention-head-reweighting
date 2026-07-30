from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge


class MlpScalingLayer(nn.Module, BaseTunerLayer):
    """Wrap an MLP block adding a (1 + a) scalar to its output.

    Intercepts the output of the wrapped module and multiplies it by (1 + a), where a is a single
    learnable scalar per adapter. This gives 1 trainable parameter per layer.

    Handles both plain tensor outputs and tuple outputs (where the MLP output is the first element).
    """

    adapter_layer_names = ("mlp_scaling",)

    def __init__(self, base_layer: nn.Module, adapter_name: str, init_value: float):
        super().__init__()
        self.base_layer = base_layer
        self.mlp_scaling = nn.ParameterDict({})
        self._active_adapter = adapter_name
        self._disable_adapters = False
        self.merged_adapters = []
        self.update_layer(adapter_name, init_value)

    def update_layer(self, adapter_name: str, init_value: float):
        if adapter_name not in self.mlp_scaling:
            if len(self.mlp_scaling) > 0:
                ref_param = next(iter(self.mlp_scaling.values()))
                device = ref_param.device
                dtype = ref_param.dtype
            else:
                base_weight = None
                for mod in self.base_layer.modules():
                    w = getattr(mod, "weight", None)
                    if w is not None:
                        base_weight = w
                        break
                if base_weight is not None:
                    device = base_weight.device
                    dtype = base_weight.dtype
                else:
                    device = torch.device("cpu")
                    dtype = torch.get_default_dtype()
            param = nn.Parameter(torch.tensor(float(init_value), device=device, dtype=dtype))
            self.mlp_scaling[adapter_name] = param
        self.set_adapter(self.active_adapters)

    def enable_adapters(self, enabled: bool) -> None:
        self._disable_adapters = not enabled

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None):
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            return
        if len(adapter_names) > 1:
            raise ValueError("MlpScaling does not support merging multiple adapters simultaneously")
        active = adapter_names[0]
        # Fold the scalar into the output projection weight of the MLP.
        # Common output projection names in HuggingFace models.
        candidate_names = ["down_proj", "c_proj", "fc2", "out_proj", "w2"]
        output_linear = None
        for name in candidate_names:
            mod = getattr(self.base_layer, name, None)
            if mod is not None and getattr(mod, "weight", None) is not None:
                output_linear = mod
                break
        if output_linear is None:
            raise TypeError(
                "MlpScaling merge: could not find output projection in MLP block. "
                "Tried: " + ", ".join(candidate_names)
            )
        with torch.no_grad():
            scale = (1 + self.mlp_scaling[active]).item()
            if safe_merge and not torch.isfinite(torch.tensor(scale)):
                raise ValueError("NaN/Inf in MlpScaling merged weight")
            output_linear.weight.data.mul_(scale)
            if output_linear.bias is not None:
                output_linear.bias.data.mul_(scale)
        self.merged_adapters.append(active)

    def unmerge(self):
        if not self.merged:
            return
        active = self.merged_adapters.pop()
        candidate_names = ["down_proj", "c_proj", "fc2", "out_proj", "w2"]
        output_linear = None
        for name in candidate_names:
            mod = getattr(self.base_layer, name, None)
            if mod is not None and getattr(mod, "weight", None) is not None:
                output_linear = mod
                break
        if output_linear is None:
            return
        with torch.no_grad():
            scale = (1 + self.mlp_scaling[active]).item()
            output_linear.weight.data.div_(scale)
            if output_linear.bias is not None:
                output_linear.bias.data.div_(scale)

    def forward(self, x: torch.Tensor, *args, **kwargs):
        if self.disable_adapters or not self.active_adapters:
            return self.base_layer(x, *args, **kwargs)
        if self.merged:
            return self.base_layer(x, *args, **kwargs)

        result = self.base_layer(x, *args, **kwargs)
        active = self.active_adapters[0]

        if isinstance(result, tuple):
            out = result[0]
            scale = (1 + self.mlp_scaling[active]).to(out.dtype)
            return (out * scale,) + result[1:]
        else:
            scale = (1 + self.mlp_scaling[active]).to(result.dtype)
            return result * scale

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "mlp_scaling." + rep
