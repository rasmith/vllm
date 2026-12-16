# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Debug probe for the ROCm 10.2 failures that only show up on MI355 DPX agents.

It prints what the GPU reports, then hashes the output of vLLM's ROCm bf16 GEMM
path for the shapes the failing tests use. The skinny kernels split their work
by the CU count, so the probe also runs them with other CU counts. Comparing the
hashes from CI with a local run shows which shapes and kernels differ.
"""

import hashlib
import json
import os

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.utils import (
    rocm_unquantized_gemm_impl,
    wvsplitkrc_dispatch,
)
from vllm.platforms import current_platform

# (in_features, out_features) of the merged linear layers vLLM runs.
SHAPES = {
    "qwen3_0.6b.qkv": (1024, 4096),
    "qwen3_0.6b.o": (2048, 1024),
    "qwen3_0.6b.gate_up": (1024, 6144),
    "qwen3_0.6b.down": (3072, 1024),
    "qwen3_0.6b.lm_head": (1024, 151936),
    "qwen3_1.7b.qkv": (2048, 4096),
    "qwen3_1.7b.o": (2048, 2048),
    "qwen3_1.7b.gate_up": (2048, 12288),
    "qwen3_1.7b.down": (6144, 2048),
    "qwen3_1.7b.lm_head": (2048, 151936),
    "granite_1b.qkv": (1024, 2048),
    "granite_1b.o": (1024, 1024),
    "granite_1b.lm_head": (1024, 49152),
}
ROWS = [1, 2, 3, 4, 5, 8, 16, 32, 64, 128]


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()[:16]


def main() -> None:
    props = torch.cuda.get_device_properties(0)
    cu_count = current_platform.num_compute_units()
    print(json.dumps({
        "device": props.name,
        "arch": props.gcnArchName,
        "multi_processor_count": props.multi_processor_count,
        "num_compute_units": cu_count,
        "total_memory_gib": round(props.total_memory / 2**30, 2),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "preferred_blas_library": str(torch.backends.cuda.preferred_blas_library()),
        "TORCH_BLAS_PREFER_HIPBLASLT": os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT"),
        "VLLM_ROCM_USE_SKINNY_GEMM": os.environ.get("VLLM_ROCM_USE_SKINNY_GEMM"),
        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
    }), flush=True)

    cu_variants = sorted({cu_count, 128, 256})
    gen = torch.Generator().manual_seed(0)
    for name, (k, m) in SHAPES.items():
        weight = (torch.randn(m, k, generator=gen) * 0.02).bfloat16().cuda()
        for n in ROWS:
            x = torch.randn(n, k, generator=gen).bfloat16().cuda()
            ref = x.double() @ weight.double().T
            out = rocm_unquantized_gemm_impl(x, weight)
            lin = torch.nn.functional.linear(x, weight)
            row = {
                "name": name, "n": n,
                "impl": digest(out),
                "linear": digest(lin),
                "impl_eq_linear": bool(torch.equal(out, lin)),
                "impl_rel_err": float((out.double() - ref).abs().max() / ref.abs().max()),
            }
            # Same inputs through the skinny kernels with other CU counts.
            if n <= 5:
                row["wvSplitK"] = {
                    cu: digest(ops.wvSplitK(weight, x, cu, None)) for cu in cu_variants
                }
            if 10 <= n <= 128 and k % 8 == 0 and k > 512 and m % 16 == 0:
                row["wvSplitKrc"] = {
                    cu: digest(ops.wvSplitKrc(x, weight, cu, None))
                    for cu in cu_variants
                    if wvsplitkrc_dispatch(n, k, m, cu)[1]
                }
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
