"""Track B: From-scratch causal stateful streaming ASR ONNX model (conv + rolling KV cache)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

INT64_MAX = (1 << 63) - 1


@dataclass(frozen=True)
class StreamingModelConfig:
    """Compact causal encoder+CTC model with explicit streaming state tensors.

    Design note: the depthwise conv (``kernel_size=5``) is strictly frame-causal
    (carries ``conv_cache = kernel_size - 1`` frames), while the rolling KV-cache
    self-attention (``cache_len=16``) is **chunk-causal** — matching the standard
    Zipformer/Emformer/FastConformer streaming paradigm where algorithmic lookahead
    equals ``chunk_frames * hop_ms``.
    """

    feat_dim: int = 80
    hidden_dim: int = 64
    vocab_size: int = 32
    kernel_size: int = 5
    cache_len: int = 16

    @property
    def conv_cache_len(self) -> int:
        return self.kernel_size - 1


def algorithmic_latency_ms(chunk_frames: int, hop_ms: float = 10.0) -> float:
    """Return worst-case algorithmic lookahead latency in ms for a chunk-causal encoder."""
    if chunk_frames <= 0 or hop_ms <= 0:
        raise ValueError("chunk_frames and hop_ms must be positive")
    return float(chunk_frames) * float(hop_ms)


def _init_weights(cfg: StreamingModelConfig, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d, h, k, v = cfg.feat_dim, cfg.hidden_dim, cfg.kernel_size, cfg.vocab_size
    return {
        "w_in": rng.normal(0.0, 1.0 / math.sqrt(d), size=(d, h)).astype(np.float32),
        "b_in": np.zeros(h, dtype=np.float32),
        "dw_conv": rng.normal(0.0, 1.0 / math.sqrt(k), size=(h, 1, k)).astype(np.float32),
        "dw_bias": np.zeros(h, dtype=np.float32),
        "pw_conv": rng.normal(0.0, 1.0 / math.sqrt(h), size=(h, h, 1)).astype(np.float32),
        "pw_bias": np.zeros(h, dtype=np.float32),
        "w_q": rng.normal(0.0, 1.0 / math.sqrt(h), size=(h, h)).astype(np.float32),
        "w_k": rng.normal(0.0, 1.0 / math.sqrt(h), size=(h, h)).astype(np.float32),
        "w_v": rng.normal(0.0, 1.0 / math.sqrt(h), size=(h, h)).astype(np.float32),
        "w_out": rng.normal(0.0, 1.0 / math.sqrt(h), size=(h, v)).astype(np.float32),
        "b_out": rng.normal(0.0, 0.05, size=(v,)).astype(np.float32),
    }


def _make_tail_slice_nodes(
    input_name: str,
    output_name: str,
    prefix: str,
    tail_len: int,
    axis: int,
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto]]:
    """Create opset-17 Slice taking last ``tail_len`` elements along ``axis``."""
    starts_name = f"{prefix}_starts"
    ends_name = f"{prefix}_ends"
    axes_name = f"{prefix}_axes"
    steps_name = f"{prefix}_steps"
    inits = [
        numpy_helper.from_array(np.array([-tail_len], dtype=np.int64), starts_name),
        numpy_helper.from_array(np.array([INT64_MAX], dtype=np.int64), ends_name),
        numpy_helper.from_array(np.array([axis], dtype=np.int64), axes_name),
        numpy_helper.from_array(np.array([1], dtype=np.int64), steps_name),
    ]
    node = helper.make_node(
        "Slice",
        [input_name, starts_name, ends_name, axes_name, steps_name],
        [output_name],
        name=f"{prefix}_slice",
    )
    return [node], inits


def build_stateful_streaming_asr_onnx(
    output_path: Path,
    cfg: StreamingModelConfig | None = None,
    seed: int = 42,
) -> tuple[Path, dict[str, np.ndarray]]:
    """Build a valid ONNX IR=9 opset=17 causal streaming ASR encoder+CTC graph.

    Explicit streaming state I/O:
      - ``x``: ``[1, T, feat_dim]`` -> ``logits``: ``[1, T, vocab_size]``
      - ``conv_cache_in`` -> ``conv_cache_out``: ``[1, hidden_dim, kernel_size - 1]``
      - ``attn_k_cache_in`` -> ``attn_k_cache_out``: ``[1, cache_len, hidden_dim]``
      - ``attn_v_cache_in`` -> ``attn_v_cache_out``: ``[1, cache_len, hidden_dim]``
    """
    cfg = cfg or StreamingModelConfig()
    weights = _init_weights(cfg, seed)
    scale = np.array([1.0 / math.sqrt(cfg.hidden_dim)], dtype=np.float32)

    initializers = [numpy_helper.from_array(arr, name) for name, arr in weights.items()]
    initializers.append(numpy_helper.from_array(scale, "attn_scale"))

    conv_slice_nodes, conv_slice_inits = _make_tail_slice_nodes(
        "h_cat", "conv_cache_out", "conv_cache", cfg.conv_cache_len, axis=2
    )
    k_slice_nodes, k_slice_inits = _make_tail_slice_nodes(
        "k_all", "attn_k_cache_out", "k_cache", cfg.cache_len, axis=1
    )
    v_slice_nodes, v_slice_inits = _make_tail_slice_nodes(
        "v_all", "attn_v_cache_out", "v_cache", cfg.cache_len, axis=1
    )
    initializers.extend(conv_slice_inits + k_slice_inits + v_slice_inits)

    nodes = [
        # Input projection: [1, T, F] -> [1, T, H]
        helper.make_node("MatMul", ["x", "w_in"], ["in_mm"], name="in_matmul"),
        helper.make_node("Add", ["in_mm", "b_in"], ["in_add"], name="in_bias"),
        helper.make_node("Relu", ["in_add"], ["h0"], name="in_relu"),
        # Causal depthwise conv with explicit left-context cache.
        helper.make_node("Transpose", ["h0"], ["h0_nct"], perm=[0, 2, 1], name="to_nct"),
        helper.make_node("Concat", ["conv_cache_in", "h0_nct"], ["h_cat"], axis=2, name="conv_cat"),
        *conv_slice_nodes,
        helper.make_node(
            "Conv",
            ["h_cat", "dw_conv", "dw_bias"],
            ["dw_out"],
            group=cfg.hidden_dim,
            kernel_shape=[cfg.kernel_size],
            pads=[0, 0],
            name="dw_conv",
        ),
        helper.make_node(
            "Conv",
            ["dw_out", "pw_conv", "pw_bias"],
            ["pw_out"],
            kernel_shape=[1],
            name="pw_conv",
        ),
        helper.make_node("Add", ["h0_nct", "pw_out"], ["h1_nct"], name="conv_res"),
        helper.make_node("Relu", ["h1_nct"], ["h1_act"], name="conv_relu"),
        helper.make_node("Transpose", ["h1_act"], ["h1"], perm=[0, 2, 1], name="to_ntc"),
        # Rolling KV-cache causal attention (attends to cache + current chunk).
        helper.make_node("MatMul", ["h1", "w_q"], ["q"], name="q_proj"),
        helper.make_node("MatMul", ["h1", "w_k"], ["k_new"], name="k_proj"),
        helper.make_node("MatMul", ["h1", "w_v"], ["v_new"], name="v_proj"),
        helper.make_node("Concat", ["attn_k_cache_in", "k_new"], ["k_all"], axis=1, name="k_cat"),
        helper.make_node("Concat", ["attn_v_cache_in", "v_new"], ["v_all"], axis=1, name="v_cat"),
        *k_slice_nodes,
        *v_slice_nodes,
        helper.make_node("Transpose", ["k_all"], ["k_all_t"], perm=[0, 2, 1], name="k_t"),
        helper.make_node("MatMul", ["q", "k_all_t"], ["attn_raw"], name="qk_mm"),
        helper.make_node("Mul", ["attn_raw", "attn_scale"], ["attn_scaled"], name="qk_scale"),
        helper.make_node("Softmax", ["attn_scaled"], ["attn_prob"], axis=-1, name="attn_softmax"),
        helper.make_node("MatMul", ["attn_prob", "v_all"], ["attn_ctx"], name="av_mm"),
        helper.make_node("Add", ["h1", "attn_ctx"], ["h2"], name="attn_res"),
        # CTC emission head: [1, T, V]
        helper.make_node("MatMul", ["h2", "w_out"], ["out_mm"], name="ctc_matmul"),
        helper.make_node("Add", ["out_mm", "b_out"], ["logits"], name="ctc_bias"),
    ]

    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "T", cfg.feat_dim]),
        helper.make_tensor_value_info(
            "conv_cache_in", TensorProto.FLOAT, [1, cfg.hidden_dim, cfg.conv_cache_len]
        ),
        helper.make_tensor_value_info(
            "attn_k_cache_in", TensorProto.FLOAT, [1, cfg.cache_len, cfg.hidden_dim]
        ),
        helper.make_tensor_value_info(
            "attn_v_cache_in", TensorProto.FLOAT, [1, cfg.cache_len, cfg.hidden_dim]
        ),
    ]
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, "T", cfg.vocab_size]),
        helper.make_tensor_value_info(
            "conv_cache_out", TensorProto.FLOAT, [1, cfg.hidden_dim, cfg.conv_cache_len]
        ),
        helper.make_tensor_value_info(
            "attn_k_cache_out", TensorProto.FLOAT, [1, cfg.cache_len, cfg.hidden_dim]
        ),
        helper.make_tensor_value_info(
            "attn_v_cache_out", TensorProto.FLOAT, [1, cfg.cache_len, cfg.hidden_dim]
        ),
    ]

    graph = helper.make_graph(nodes, "stateful_streaming_asr", inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    return output_path, weights


def numpy_streaming_step(
    x_chunk: np.ndarray,
    conv_cache: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    weights: dict[str, np.ndarray],
    cfg: StreamingModelConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy causal reference implementation for exact ONNX parity testing."""
    h0 = np.maximum(x_chunk @ weights["w_in"] + weights["b_in"], 0.0)
    h0_nct = np.transpose(h0, (0, 2, 1))
    h_cat = np.concatenate([conv_cache, h0_nct], axis=2)
    conv_cache_out = h_cat[:, :, -cfg.conv_cache_len :].copy()

    t_len = x_chunk.shape[1]
    dw = np.empty((1, cfg.hidden_dim, t_len), dtype=np.float32)
    dw_w = weights["dw_conv"][:, 0, :]
    for t in range(t_len):
        window = h_cat[0, :, t : t + cfg.kernel_size]
        dw[0, :, t] = np.sum(window * dw_w, axis=1) + weights["dw_bias"]
    pw_w = weights["pw_conv"][:, :, 0]
    pw = np.einsum("oi,bit->bot", pw_w, dw) + weights["pw_bias"][None, :, None]
    h1_nct = np.maximum(h0_nct + pw, 0.0)
    h1 = np.transpose(h1_nct, (0, 2, 1))

    q = h1 @ weights["w_q"]
    k_new = h1 @ weights["w_k"]
    v_new = h1 @ weights["w_v"]
    k_all = np.concatenate([k_cache, k_new], axis=1)
    v_all = np.concatenate([v_cache, v_new], axis=1)
    k_cache_out = k_all[:, -cfg.cache_len :, :].copy()
    v_cache_out = v_all[:, -cfg.cache_len :, :].copy()

    scores = (q @ np.transpose(k_all, (0, 2, 1))) / math.sqrt(cfg.hidden_dim)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    ctx = probs @ v_all
    h2 = h1 + ctx
    logits = h2 @ weights["w_out"] + weights["b_out"]
    return logits.astype(np.float32), conv_cache_out, k_cache_out, v_cache_out


class StatefulOnnxStreamingEngine:
    """Runs chunk-by-chunk ONNX inference with explicit carried cache tensors."""

    def __init__(
        self,
        onnx_path: Path,
        cfg: StreamingModelConfig | None = None,
        intra_op_num_threads: int = 1,
        allow_spinning: bool = False,
    ) -> None:
        self.cfg = cfg or StreamingModelConfig()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_num_threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry(
            "session.intra_op.allow_spinning", "1" if allow_spinning else "0"
        )
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self._sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self) -> None:
        self.conv_cache = np.zeros(
            (1, self.cfg.hidden_dim, self.cfg.conv_cache_len), dtype=np.float32
        )
        self.k_cache = np.zeros((1, self.cfg.cache_len, self.cfg.hidden_dim), dtype=np.float32)
        self.v_cache = np.zeros((1, self.cfg.cache_len, self.cfg.hidden_dim), dtype=np.float32)

    def get_feed_dict(self, feats_chunk: np.ndarray) -> dict[str, np.ndarray]:
        x = np.asarray(feats_chunk, dtype=np.float32)
        if x.ndim == 2:
            x = x[None, :, :]
        return {
            "x": x,
            "conv_cache_in": self.conv_cache,
            "attn_k_cache_in": self.k_cache,
            "attn_v_cache_in": self.v_cache,
        }

    def step(self, feats_chunk: np.ndarray) -> tuple[np.ndarray, float]:
        """Run one chunk forward, update internal state caches, return ``(logits, latency_ms)``."""
        feeds = self.get_feed_dict(feats_chunk)
        t0 = time.perf_counter()
        logits, self.conv_cache, self.k_cache, self.v_cache = self._sess.run(None, feeds)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return np.asarray(logits, dtype=np.float32), elapsed_ms
