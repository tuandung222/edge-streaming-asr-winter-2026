"""Reference PyTorch -> stateful ONNX export for Causal Streaming Conv+Attention CTC.

Run standalone without polluting pyproject.toml:
    uv run --with torch --with onnxruntime --with numpy python scripts/export_pytorch_streaming.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn


class CausalStreamingConvAttnCTC(nn.Module):
    """Frame-causal depthwise conv + chunk-causal rolling KV-cache attention encoder."""

    def __init__(
        self,
        feat_dim: int = 80,
        hidden_dim: int = 64,
        vocab_size: int = 32,
        kernel_size: int = 5,
        cache_len: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.conv_cache_len = kernel_size - 1
        self.cache_len = cache_len

        self.in_proj = nn.Linear(feat_dim, hidden_dim)
        self.dw_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, groups=hidden_dim)
        self.pw_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ctc_head = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        x: torch.Tensor,
        conv_cache_in: torch.Tensor,
        attn_k_cache_in: torch.Tensor,
        attn_v_cache_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h0 = torch.relu(self.in_proj(x))
        h0_nct = h0.transpose(1, 2)
        h_cat = torch.cat([conv_cache_in, h0_nct], dim=2)
        conv_cache_out = h_cat[:, :, -self.conv_cache_len :]
        h1_nct = torch.relu(h0_nct + self.pw_conv(self.dw_conv(h_cat)))
        h1 = h1_nct.transpose(1, 2)

        q = self.q_proj(h1)
        k_all = torch.cat([attn_k_cache_in, self.k_proj(h1)], dim=1)
        v_all = torch.cat([attn_v_cache_in, self.v_proj(h1)], dim=1)
        k_cache_out = k_all[:, -self.cache_len :, :]
        v_cache_out = v_all[:, -self.cache_len :, :]

        attn_scores = torch.matmul(q, k_all.transpose(1, 2)) / math.sqrt(self.hidden_dim)
        attn_prob = torch.softmax(attn_scores, dim=-1)
        h2 = h1 + torch.matmul(attn_prob, v_all)
        logits = self.ctc_head(h2)
        return logits, conv_cache_out, k_cache_out, v_cache_out


def main() -> None:
    torch.manual_seed(42)
    model = CausalStreamingConvAttnCTC().eval()
    out_path = Path("artifacts/pytorch_streaming_asr.onnx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_x = torch.randn(1, 4, 80)
    dummy_cc = torch.zeros(1, 64, 4)
    dummy_kc = torch.zeros(1, 16, 64)
    dummy_vc = torch.zeros(1, 16, 64)

    torch.onnx.export(
        model,
        (dummy_x, dummy_cc, dummy_kc, dummy_vc),
        str(out_path),
        input_names=["x", "conv_cache_in", "attn_k_cache_in", "attn_v_cache_in"],
        output_names=["logits", "conv_cache_out", "attn_k_cache_out", "attn_v_cache_out"],
        dynamic_axes={"x": {1: "T"}, "logits": {1: "T"}},
        opset_version=17,
    )

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    cc, kc, vc = dummy_cc.clone(), dummy_kc.clone(), dummy_vc.clone()
    cc_np, kc_np, vc_np = cc.numpy(), kc.numpy(), vc.numpy()
    max_diff = 0.0
    for step in range(5):
        xc = torch.randn(1, 4, 80)
        with torch.no_grad():
            y_pt, cc, kc, vc = model(xc, cc, kc, vc)
        y_ox, cc_np, kc_np, vc_np = sess.run(
            None,
            {
                "x": xc.numpy(),
                "conv_cache_in": cc_np,
                "attn_k_cache_in": kc_np,
                "attn_v_cache_in": vc_np,
            },
        )
        max_diff = max(max_diff, float(np.max(np.abs(y_pt.numpy() - y_ox))))
        print(f"chunk={step} | max_abs_diff={max_diff:.2e}")
    assert max_diff < 1e-5
    print(f"Exported & verified -> {out_path} (max_diff={max_diff:.2e})")


if __name__ == "__main__":
    main()
