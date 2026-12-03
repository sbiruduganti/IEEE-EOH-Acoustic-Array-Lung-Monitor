from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

import brevitas.nn as qnn
from brevitas.quant import (
    Int8WeightPerTensorFloat,
    Int8ActPerTensorFloat,
    Uint8ActPerTensorFixedPoint,
    Uint8ActPerTensorFloat,
)
from brevitas.export import export_qonnx


class SharedAudioBackboneQAT(nn.Module):
    """
    Strictly FINN-legal 8-bit (W8A8) quantized 2D CNN backbone:
      - Input QuantIdentity: 8-bit unsigned fixed-point [0, 1] matching RTL UINT8 [0..255]
      - Conv1, Conv2, Conv3: 8-bit signed weights & 8-bit unsigned ReLU activations
      - Fixed kernel/stride QuantAvgPool2d(16, 16): avoids AdaptiveAvgPool2d GatherND/Where/Div graphs
    """

    def __init__(self, bit_width: int = 8):
        super().__init__()

        # Explicit 8-bit unsigned input quantizer for FINN's first layer stream
        self.input_quant = qnn.QuantIdentity(
            act_quant=Uint8ActPerTensorFixedPoint,
            bit_width=bit_width,
            min_val=0.0,
            max_val=1.0,
            return_quant_tensor=True,
        )

        # Conv Block 1: W8A8 (128x128 -> 64x64)
        self.conv1 = qnn.QuantConv2d(
            1, 16, kernel_size=3, padding=1, bias=False,
            weight_quant=Int8WeightPerTensorFloat,
            weight_bit_width=bit_width,
            return_quant_tensor=True,
        )
        self.bn1 = nn.BatchNorm2d(16)
        self.act1 = qnn.QuantReLU(
            act_quant=Uint8ActPerTensorFloat,
            bit_width=bit_width,
            return_quant_tensor=True,
        )
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Conv Block 2: W8A8 (64x64 -> 32x32)
        self.conv2 = qnn.QuantConv2d(
            16, 32, kernel_size=3, padding=1, bias=False,
            weight_quant=Int8WeightPerTensorFloat,
            weight_bit_width=bit_width,
            return_quant_tensor=True,
        )
        self.bn2 = nn.BatchNorm2d(32)
        self.act2 = qnn.QuantReLU(
            act_quant=Uint8ActPerTensorFloat,
            bit_width=bit_width,
            return_quant_tensor=True,
        )
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Conv Block 3: W8A8 (32x32 -> 16x16)
        self.conv3 = qnn.QuantConv2d(
            32, 64, kernel_size=3, padding=1, bias=False,
            weight_quant=Int8WeightPerTensorFloat,
            weight_bit_width=bit_width,
            return_quant_tensor=True,
        )
        self.bn3 = nn.BatchNorm2d(64)
        self.act3 = qnn.QuantReLU(
            act_quant=Uint8ActPerTensorFloat,
            bit_width=bit_width,
            return_quant_tensor=True,
        )
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fixed 16x16 integer pooling (16 / 16 = 1 cleanly, zero GatherND/Where nodes)
        self.global_pool = qnn.QuantAvgPool2d(
            kernel_size=16,
            stride=16,
            bit_width=bit_width,
            return_quant_tensor=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_quant(x)
        x = self.pool1(self.act1(self.bn1(self.conv1(x))))
        x = self.pool2(self.act2(self.bn2(self.conv2(x))))
        x = self.pool3(self.act3(self.bn3(self.conv3(x))))
        x = self.global_pool(x)
        return torch.flatten(x, 1)  # (B, 64)


class HierarchicalICBHIModelQAT(nn.Module):
    """
    Uniform 8-bit (W8A8) Audio-Only Shared Backbone + 3 Binary Gate Heads (27,958 params).
    Includes `forward_finn()` returning a single flat tensor (B, 6) of all three
    gate logits so Brevitas's QONNX exporter compiles the ENTIRE model onto the FPGA.
    """

    def __init__(self, bit_width: int = 8):
        super().__init__()
        self.backbone = SharedAudioBackboneQAT(bit_width=bit_width)

        # Shared 8-bit quantized projection: 64 -> 64
        self.fc_proj = qnn.QuantLinear(
            64, 64, bias=True,
            weight_quant=Int8WeightPerTensorFloat,
            weight_bit_width=bit_width,
            bias_quant=None,
            return_quant_tensor=True,
        )
        self.fc_act = qnn.QuantReLU(
            act_quant=Uint8ActPerTensorFloat,
            bit_width=bit_width,
            return_quant_tensor=True,
        )
        self.dropout = nn.Dropout(p=0.25)

        # Three 2-class binary gate heads (8-bit weights & 8-bit output quantizers)
        self.gate1_head = qnn.QuantLinear(
            64, 2, bias=True,
            weight_quant=Int8WeightPerTensorFloat,
            weight_bit_width=bit_width,
            output_quant=Int8ActPerTensorFloat,
            output_bit_width=bit_width,
        )
        self.gate2_head = qnn.QuantLinear(
            64, 2, bias=True,
            weight_quant=Int8WeightPerTensorFloat,
            weight_bit_width=bit_width,
            output_quant=Int8ActPerTensorFloat,
            output_bit_width=bit_width,
        )
        self.gate3_head = qnn.QuantLinear(
            64, 2, bias=True,
            weight_quant=Int8WeightPerTensorFloat,
            weight_bit_width=bit_width,
            output_quant=Int8ActPerTensorFloat,
            output_bit_width=bit_width,
        )

    @staticmethod
    def gate_logits_to_tree_log_probs(
        g1_logits: torch.Tensor, g2_logits: torch.Tensor, g3_logits: torch.Tensor
    ) -> torch.Tensor:
        lp1 = F.log_softmax(g1_logits, dim=-1)
        lp2 = F.log_softmax(g2_logits, dim=-1)
        lp3 = F.log_softmax(g3_logits, dim=-1)

        lp_healthy = lp1[..., 0:1]
        lp_diseased = lp1[..., 1:2]
        lp_copd = lp_diseased + lp2[..., 0:1]
        lp_acute = lp_diseased + lp2[..., 1:2]
        lp_pneumonia = lp_acute + lp3[..., 0:1]
        lp_urti = lp_acute + lp3[..., 1:2]

        return torch.cat([lp_healthy, lp_copd, lp_pneumonia, lp_urti], dim=-1)

    def forward_finn(self, spectrogram: torch.Tensor) -> torch.Tensor:
        """
        Pure FINN-exportable forward path:
          Input:  (1, 1, 128, 128) UINT8-quantized spectrogram
          Output: (1, 6) concatenated gate logits [g1_0, g1_1, g2_0, g2_1, g3_0, g3_1]
        """
        feat = self.backbone(spectrogram)
        shared = self.dropout(self.fc_act(self.fc_proj(feat)))
        g1 = self.gate1_head(shared)
        g2 = self.gate2_head(shared)
        g3 = self.gate3_head(shared)
        return torch.cat([g1, g2, g3], dim=-1)

    def forward(
        self,
        spectrogram: torch.Tensor,
        return_per_channel: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if spectrogram.dim() == 5:
            b, ch, c, f, t = spectrogram.shape
            flat_spec = spectrogram.view(b * ch, c, f, t)
            raw_6 = self.forward_finn(flat_spec)
            g1, g2, g3 = raw_6[:, 0:2], raw_6[:, 2:4], raw_6[:, 4:6]
            tree_lp = self.gate_logits_to_tree_log_probs(g1, g2, g3).view(b, ch, 4)
            agg_lp = F.log_softmax(tree_lp.mean(dim=1), dim=-1)

            res = {
                "tree_log_probs": agg_lp,
                "g1_logits": g1.view(b, ch, 2).mean(dim=1),
                "g2_logits": g2.view(b, ch, 2).mean(dim=1),
                "g3_logits": g3.view(b, ch, 2).mean(dim=1),
            }
            if return_per_channel:
                res["per_channel_probs"] = torch.exp(tree_lp)
            return res

        raw_6 = self.forward_finn(spectrogram)
        g1_logits, g2_logits, g3_logits = raw_6[:, 0:2], raw_6[:, 2:4], raw_6[:, 4:6]
        tree_log_probs = self.gate_logits_to_tree_log_probs(g1_logits, g2_logits, g3_logits)
        return {
            "tree_log_probs": tree_log_probs,
            "g1_logits": g1_logits,
            "g2_logits": g2_logits,
            "g3_logits": g3_logits,
        }


def load_fp32_weights_into_qat(
    qat_model: HierarchicalICBHIModelQAT, fp32_state_dict: Dict[str, torch.Tensor]
) -> Tuple[int, int]:
    """
    Warm-starts the 8-bit Brevitas QAT model from converged FP32 audio-only weights,
    mapping `fusion.0.*` -> `fc_proj.*` and copying all conv/bn/head parameters.
    """
    mapped_sd = {}
    for k, v in fp32_state_dict.items():
        if k.startswith("fusion.0."):
            mapped_sd[k.replace("fusion.0.", "fc_proj.")] = v
        else:
            mapped_sd[k] = v

    incompatible = qat_model.load_state_dict(mapped_sd, strict=False)
    non_quant_missing = [
        k for k in incompatible.missing_keys
        if "quant" not in k and "tracker" not in k and "observer" not in k
    ]
    if non_quant_missing:
        raise RuntimeError(f"Unexpected missing model weights during warm-start: {non_quant_missing}")
    return len(mapped_sd), len(incompatible.missing_keys)


class _FINNExportWrapper(nn.Module):
    def __init__(self, qat_model: HierarchicalICBHIModelQAT):
        super().__init__()
        self.qat_model = qat_model

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        return self.qat_model.forward_finn(spectrogram)


def export_finn_qonnx(
    qat_model: HierarchicalICBHIModelQAT,
    export_path: str,
    input_shape: Tuple[int, int, int, int] = (1, 1, 128, 128),
) -> str:
    qat_model.eval()
    device = next(qat_model.parameters()).device
    wrapper = _FINNExportWrapper(qat_model).to(device)
    wrapper.eval()

    dummy_input = torch.randint(0, 256, input_shape, device=device, dtype=torch.float32) / 255.0
    export_qonnx(wrapper, dummy_input, export_path=export_path)
    return export_path