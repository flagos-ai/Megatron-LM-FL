# Copyright (c) 2026, FlagOS Contributors. All rights reserved.
"""TP=1 BF16 split-vocabulary Triton cross-entropy kernel.

Computes exact FP32 online-softmax reduction statistics across vocabulary tiles
(`block_cols=4096`) without materializing full FP32 logits or softmax buffers,
saving only per-row `(max, sum)` statistics (`8 bytes/token`) for backward.
Falls back cleanly to the caller-supplied implementation whenever metadata falls
outside the supported `(TP=1, BF16, contiguous, label_smoothing=0)` contract.
"""

_KERNELS = None
_FUNCTION = None


class UnsupportedCE(RuntimeError):
    """Raised internally when inputs fall outside the split-vocab CE contract."""


def plan(
    shape,
    target_shape,
    *,
    dtype="torch.bfloat16",
    target_dtype="torch.int64",
    device="cuda",
    target_device="cuda",
    contiguous=True,
    target_contiguous=True,
    tp_world_size=1,
    tp_rank=0,
    label_smoothing=0.0,
    block_cols=4096,
    max_workspace_bytes=32 << 20,
):
    """Metadata-only admission check and explicit row-statistics workspace bound."""
    if (
        len(shape) != 3
        or len(target_shape) != 2
        or tuple(shape[:2]) != tuple(target_shape)
        or any(type(x) is not int or x <= 0 for x in shape)
        or dtype != "torch.bfloat16"
        or target_dtype != "torch.int64"
        or device != "cuda"
        or target_device != "cuda"
        or contiguous is not True
        or target_contiguous is not True
        or type(tp_world_size) is not int
        or tp_world_size != 1
        or type(tp_rank) is not int
        or tp_rank != 0
        or type(label_smoothing) not in (float, int)
        or label_smoothing != 0.0
        or type(block_cols) is not int
        or block_cols not in (1024, 2048, 4096)
        or type(max_workspace_bytes) is not int
        or max_workspace_bytes <= 0
    ):
        raise UnsupportedCE("Outside the TP1/BF16/contiguous/no-smoothing contract")
    rows = shape[0] * shape[1]
    splits = (shape[2] + block_cols - 1) // block_cols
    workspace = rows * (2 * splits + 3) * 4
    if splits > 1024 or workspace > max_workspace_bytes or rows > 32768:
        raise UnsupportedCE("Row statistics exceed workspace, split, or row bound")
    return {"rows": rows, "vocab": shape[2], "splits": splits, "block_cols": block_cols}


def _kernels():
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def partial_stats(X, PM, PS, V: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        part = tl.program_id(1)
        cols = part * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + row * V + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
        maximum = tl.max(x, 0)
        total = tl.sum(tl.exp(x - maximum), 0)
        tl.store(PM + row * SPLITS + part, maximum)
        tl.store(PS + row * SPLITS + part, total)

    @triton.jit
    def finish_stats(
        X,
        Y,
        PM,
        PS,
        RM,
        RS,
        LOSS,
        V: tl.constexpr,
        SPLITS: tl.constexpr,
        BLOCK_SPLITS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        parts = tl.arange(0, BLOCK_SPLITS)
        maxima = tl.load(PM + row * SPLITS + parts, mask=parts < SPLITS, other=-float("inf"))
        sums = tl.load(PS + row * SPLITS + parts, mask=parts < SPLITS, other=0.0)
        maximum = tl.max(maxima, 0)
        total = tl.sum(sums * tl.exp(maxima - maximum), 0)
        label = tl.load(Y + row)
        valid = (label >= 0) & (label < V)
        target = tl.load(X + row * V + label, mask=valid, other=0.0).to(tl.float32)
        predicted_shifted = tl.where(valid, target - maximum, 0.0)
        tl.store(RM + row, maximum)
        tl.store(RS + row, total)
        tl.store(LOSS + row, tl.log(total) - predicted_shifted)

    @triton.jit
    def backward_tiles(X, Y, RM, RS, GO, DX, V: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        part = tl.program_id(1)
        cols = part * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + row * V + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
        maximum = tl.load(RM + row)
        total = tl.load(RS + row)
        label = tl.load(Y + row)
        upstream = tl.load(GO + row).to(tl.float32)
        probability = tl.exp(x - maximum) / total
        gradient = (probability - tl.where(cols == label, 1.0, 0.0)) * upstream
        tl.store(DX + row * V + cols, gradient, mask=cols < V)

    _KERNELS = (triton, partial_stats, finish_stats, backward_tiles)
    return _KERNELS


def _function(torch):
    global _FUNCTION
    if _FUNCTION is not None:
        return _FUNCTION

    class SplitVocabCE(torch.autograd.Function):
        """Autograd wrapper for split-vocabulary cross-entropy kernels."""

        @staticmethod
        def forward(ctx, logits, labels, block_cols):
            """Compute tiled online-softmax cross-entropy loss and save row stats."""
            triton, partial, finish, _ = _kernels()
            rows = labels.numel()
            vocab = logits.shape[-1]
            splits = triton.cdiv(vocab, block_cols)
            pm = torch.empty((rows, splits), dtype=torch.float32, device=logits.device)
            ps = torch.empty_like(pm)
            maximum = torch.empty((rows,), dtype=torch.float32, device=logits.device)
            total = torch.empty_like(maximum)
            loss = torch.empty_like(maximum)
            with torch.cuda.device(logits.device):
                partial[(rows, splits)](logits, pm, ps, vocab, splits, block_cols, num_warps=4)
                finish[(rows,)](
                    logits,
                    labels,
                    pm,
                    ps,
                    maximum,
                    total,
                    loss,
                    vocab,
                    splits,
                    triton.next_power_of_2(splits),
                    num_warps=4,
                )
            ctx.save_for_backward(logits, labels, maximum, total)
            ctx.block_cols = block_cols
            return loss.view(labels.shape)

        @staticmethod
        def backward(ctx, grad_output):
            """Compute BF16 logits gradient from saved row softmax statistics."""
            if torch.is_grad_enabled():
                raise UnsupportedCE("Only first-order CE backward is supported")
            logits, labels, maximum, total = ctx.saved_tensors
            _, _, _, backward = _kernels()
            gradient = torch.empty_like(logits)
            upstream = grad_output.contiguous()
            if upstream.dtype != torch.float32 or upstream.device != logits.device:
                raise UnsupportedCE("Unexpected upstream CE gradient")
            splits = (logits.shape[-1] + ctx.block_cols - 1) // ctx.block_cols
            with torch.cuda.device(logits.device):
                backward[(labels.numel(), splits)](
                    logits,
                    labels,
                    maximum,
                    total,
                    upstream,
                    gradient,
                    logits.shape[-1],
                    ctx.block_cols,
                    num_warps=4,
                )
            return gradient, None, None

    _FUNCTION = SplitVocabCE
    return _FUNCTION


def split_vocab_cross_entropy(
    logits,
    target,
    chunk_size=1024,
    tp_group=None,
    *,
    enabled=False,
    fallback=None,
    label_smoothing=0.0,
    block_cols=4096,
    max_workspace_bytes=32 << 20,
):
    """Split-vocabulary fast path for TP=1 BF16 chunked cross entropy."""
    try:
        if (
            enabled is not True
            or tp_group is None
            or type(chunk_size) is not int
            or chunk_size <= 0
        ):
            raise UnsupportedCE("Explicit opt-in, valid TP group, and positive chunk size required")
        import torch

        if (
            type(logits) is not torch.Tensor
            or type(target) is not torch.Tensor
            or not torch.distributed.is_initialized()
            or not isinstance(tp_group, torch.distributed.ProcessGroup)
        ):
            raise UnsupportedCE("Plain torch tensors and initialized TP group required")
        if logits.is_conj() or logits.is_neg() or target.is_conj() or target.is_neg():
            raise UnsupportedCE("Conjugate/negative lazy views are unsupported")
        plan(
            tuple(logits.shape),
            tuple(target.shape),
            dtype=str(logits.dtype),
            target_dtype=str(target.dtype),
            device=logits.device.type,
            target_device=target.device.type,
            contiguous=logits.is_contiguous(),
            target_contiguous=target.is_contiguous(),
            tp_world_size=tp_group.size(),
            tp_rank=tp_group.rank(),
            label_smoothing=label_smoothing,
            block_cols=block_cols,
            max_workspace_bytes=max_workspace_bytes,
        )
        if logits.device != target.device or target.requires_grad:
            raise UnsupportedCE("Target device mismatch or requires_grad=True")
    except UnsupportedCE:
        if fallback is None:
            raise
        return fallback(logits, target, label_smoothing, chunk_size)
    return _function(torch).apply(logits, target, block_cols)
