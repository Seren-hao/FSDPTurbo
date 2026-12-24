# Copyright 2026 Huawei Technologies Co., Ltd.
"""GLM54 dedicated NPU/Triton fused operators."""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
    _triton_jit = triton.jit
except ImportError:
    triton = None

    class _DummyTL:
        constexpr = object

    tl = _DummyTL()
    HAS_TRITON = False

    def _triton_jit(fn):
        return fn

try:
    import torch_npu
except ImportError:
    torch_npu = None

HAS_TORCH_NPU = torch_npu is not None


# ==============================================================================
# 1. Fused Split + Interleaved Partial RoPE for Glm54Attention Q [1, S, 64, 256]
# ==============================================================================
@_triton_jit
def _split_rope_i32_pers_fwd(
    Q_ptr, Q_i32_ptr, Cos_ptr, Sin_ptr, Qn_ptr, Qr_i32_ptr,
    S, stride_cs, stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    hs = tl.arange(0, 64)
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)
    for s in range(pid, S, npg):
        base_in = (s * 64 + hs[:, None]) * 256
        base_nope = (s * 64 + hs[:, None]) * 192
        x0 = tl.load(Q_ptr + base_in + c128[None, :])
        tl.store(Qn_ptr + base_nope + c128[None, :], x0)
        x1 = tl.load(Q_ptr + base_in + 128 + c64[None, :])
        tl.store(Qn_ptr + base_nope + 128 + c64[None, :], x1)

        pair = tl.load(Q_i32_ptr + (s * 64 + hs[:, None]) * 128 + 96 + c32[None, :])
        xe = ((pair & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        xo = (pair & (-65536)).to(tl.float32, bitcast=True)
        cos = tl.load(Cos_ptr + s * stride_cs + c32).to(tl.float32)[None, :]
        sin = tl.load(Sin_ptr + s * stride_ss + c32).to(tl.float32)[None, :]
        ye = xe * cos - xo * sin
        yo = xo * cos + xe * sin
        ye_i32 = (ye.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) & 0xFFFF
        yo_i32 = (yo.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) << 16
        tl.store(Qr_i32_ptr + (s * 64 + hs[:, None]) * 32 + c32[None, :], ye_i32 | yo_i32)


@_triton_jit
def _split_rope_i32_pers_bwd(
    dQn_ptr, dQr_i32_ptr, Cos_ptr, Sin_ptr, dQ_ptr, dQ_i32_ptr,
    S, stride_cs, stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    hs = tl.arange(0, 64)
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)
    for s in range(pid, S, npg):
        base_out = (s * 64 + hs[:, None]) * 256
        base_nope = (s * 64 + hs[:, None]) * 192
        dn0 = tl.load(dQn_ptr + base_nope + c128[None, :])
        tl.store(dQ_ptr + base_out + c128[None, :], dn0)
        dn1 = tl.load(dQn_ptr + base_nope + 128 + c64[None, :])
        tl.store(dQ_ptr + base_out + 128 + c64[None, :], dn1)

        pair = tl.load(dQr_i32_ptr + (s * 64 + hs[:, None]) * 32 + c32[None, :])
        dye = ((pair & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        dyo = (pair & (-65536)).to(tl.float32, bitcast=True)
        cos = tl.load(Cos_ptr + s * stride_cs + c32).to(tl.float32)[None, :]
        sin = tl.load(Sin_ptr + s * stride_ss + c32).to(tl.float32)[None, :]
        dxe = dye * cos + dyo * sin
        dxo = dyo * cos - dye * sin
        dxe_i32 = (dxe.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) & 0xFFFF
        dxo_i32 = (dxo.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) << 16
        tl.store(dQ_i32_ptr + (s * 64 + hs[:, None]) * 128 + 96 + c32[None, :], dxe_i32 | dxo_i32)


class _SplitPartialRoPEBSND(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor):
        q = q.contiguous()
        if cos_half.stride(-1) != 1:
            cos_half = cos_half.contiguous()
        if sin_half.stride(-1) != 1:
            sin_half = sin_half.contiguous()
        S = q.shape[1]
        qn = torch.empty((1, S, 64, 192), dtype=q.dtype, device=q.device)
        qr = torch.empty((1, S, 64, 64), dtype=q.dtype, device=q.device)
        _split_rope_i32_pers_fwd[(128,)](
            q, q.view(torch.int32), cos_half, sin_half, qn, qr.view(torch.int32),
            S, cos_half.stride(0), sin_half.stride(0),
        )
        ctx.save_for_backward(cos_half, sin_half)
        return qn, qr

    @staticmethod
    def backward(ctx, dqn: torch.Tensor, dqr: torch.Tensor):
        cos_half, sin_half = ctx.saved_tensors
        S = cos_half.shape[0]
        dqn_c = torch.zeros((1, S, 64, 192), dtype=dqr.dtype, device=dqr.device) if dqn is None else dqn.contiguous()
        dqr_c = torch.zeros((1, S, 64, 64), dtype=dqn_c.dtype, device=dqn_c.device) if dqr is None else dqr.contiguous()
        dq = torch.empty((1, S, 64, 256), dtype=dqn_c.dtype, device=dqn_c.device)
        _split_rope_i32_pers_bwd[(128,)](
            dqn_c, dqr_c.view(torch.int32), cos_half, sin_half, dq, dq.view(torch.int32),
            S, cos_half.stride(0), sin_half.stride(0),
        )
        return dq, None, None


def split_partial_rope_bsnd(q: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor):
    """Split [1, S, 64, 256] Q into contiguous (query_nope [1, S, 64, 192], rotated query_rope [1, S, 64, 64])."""
    return _SplitPartialRoPEBSND.apply(q, cos_half, sin_half)

# ==============================================================================
# 2. Fused Leading Partial RoPE + Half-Split Layout for Glm54Indexer [1, S, H, 128]
# ==============================================================================
@_triton_jit
def _idx_partial_rope_fwd_i32(
    X_ptr, X_i32_ptr, Cos_ptr, Sin_ptr, Out_ptr,
    S, H: tl.constexpr, stride_cs, stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    hs = tl.arange(0, H)
    c32 = tl.arange(0, 32)
    c64 = tl.arange(0, 64)
    for s in range(pid, S, npg):
        base_i32 = (s * H + hs[:, None]) * 64 + c32[None, :]
        pair = tl.load(X_i32_ptr + base_i32)
        xe = ((pair & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        xo = (pair & (-65536)).to(tl.float32, bitcast=True)
        cos = tl.load(Cos_ptr + s * stride_cs + c32).to(tl.float32)[None, :]
        sin = tl.load(Sin_ptr + s * stride_ss + c32).to(tl.float32)[None, :]
        ye = (xe * cos - xo * sin).to(tl.bfloat16)
        yo = (xo * cos + xe * sin).to(tl.bfloat16)
        base_out = (s * H + hs[:, None]) * 128
        tl.store(Out_ptr + base_out + c32[None, :], ye)
        tl.store(Out_ptr + base_out + 32 + c32[None, :], yo)
        nope = tl.load(X_ptr + base_out + 64 + c64[None, :])
        tl.store(Out_ptr + base_out + 64 + c64[None, :], nope)


@_triton_jit
def _idx_partial_rope_bwd_i32(
    dOut_ptr, Cos_ptr, Sin_ptr, dX_ptr, dX_i32_ptr,
    S, H: tl.constexpr, stride_cs, stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    hs = tl.arange(0, H)
    c32 = tl.arange(0, 32)
    c64 = tl.arange(0, 64)
    for s in range(pid, S, npg):
        base_out = (s * H + hs[:, None]) * 128
        dye = tl.load(dOut_ptr + base_out + c32[None, :]).to(tl.float32)
        dyo = tl.load(dOut_ptr + base_out + 32 + c32[None, :]).to(tl.float32)
        cos = tl.load(Cos_ptr + s * stride_cs + c32).to(tl.float32)[None, :]
        sin = tl.load(Sin_ptr + s * stride_ss + c32).to(tl.float32)[None, :]
        dxe = dye * cos + dyo * sin
        dxo = dyo * cos - dye * sin
        dxe_i32 = (dxe.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) & 0xFFFF
        dxo_i32 = (dxo.to(tl.bfloat16).to(tl.int16, bitcast=True)).to(tl.int32) << 16
        tl.store(dX_i32_ptr + (s * H + hs[:, None]) * 64 + c32[None, :], dxe_i32 | dxo_i32)
        dnope = tl.load(dOut_ptr + base_out + 64 + c64[None, :]).to(tl.bfloat16)
        tl.store(dX_ptr + base_out + 64 + c64[None, :], dnope)


class _IdxPartialRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor):
        x = x.contiguous()
        if cos_half.stride(-1) != 1:
            cos_half = cos_half.contiguous()
        if sin_half.stride(-1) != 1:
            sin_half = sin_half.contiguous()
        _, S, H, _ = x.shape
        out = torch.empty_like(x)
        npg = 128 if H >= 8 else 64
        _idx_partial_rope_fwd_i32[(npg,)](
            x, x.view(torch.int32), cos_half, sin_half, out,
            S, H, cos_half.stride(0), sin_half.stride(0),
        )
        ctx.save_for_backward(cos_half, sin_half)
        ctx.H = H
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        cos_half, sin_half = ctx.saved_tensors
        dout = dout.contiguous()
        S = cos_half.shape[0]
        dx = torch.empty_like(dout)
        npg = 128 if ctx.H >= 8 else 64
        _idx_partial_rope_bwd_i32[(npg,)](
            dout, cos_half, sin_half, dx, dx.view(torch.int32),
            S, ctx.H, cos_half.stride(0), sin_half.stride(0),
        )
        return dx, None, None


def idx_partial_rope(x: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor) -> torch.Tensor:
    return _IdxPartialRoPE.apply(x, cos_half, sin_half)


# ==============================================================================
# 3. DualSwiGLU for Glm54MLP (avoids ConcatD + Slice)
# ==============================================================================
@_triton_jit
def _dual_swiglu_fwd(G_ptr, U_ptr, O_ptr, M, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    off = rm[:, None] * N + rn[None, :]
    g = tl.load(G_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(O_ptr + off, (g * tl.sigmoid(g) * u).to(tl.bfloat16), mask=mask)


@_triton_jit
def _dual_swiglu_bwd(dO_ptr, G_ptr, U_ptr, dG_ptr, dU_ptr, M, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    off = rm[:, None] * N + rn[None, :]
    do = tl.load(dO_ptr + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + off, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    tl.store(dU_ptr + off, (do * g * sig).to(tl.bfloat16), mask=mask)
    tl.store(dG_ptr + off, (do * u * sig * (1.0 + g * (1.0 - sig))).to(tl.bfloat16), mask=mask)


class _DualSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        gate = gate.contiguous()
        up = up.contiguous()
        M = gate.numel() // gate.shape[-1]
        N = gate.shape[-1]
        out = torch.empty_like(gate)
        BM, BN = 32, 256
        _dual_swiglu_fwd[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            gate, up, out, M, N=N, BM=BM, BN=BN,
        )
        ctx.save_for_backward(gate, up)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        M = gate.numel() // gate.shape[-1]
        N = gate.shape[-1]
        dg = torch.empty_like(gate)
        du = torch.empty_like(up)
        BM, BN = 32, 256
        _dual_swiglu_bwd[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            grad_out, gate, up, dg, du, M, N=N, BM=BM, BN=BN,
        )
        return dg, du


def dual_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _DualSwiGLU.apply(gate, up)


# ==============================================================================
# 4. Fused BF16->FP32 Linear (avoids full-activation Cast for Router & Indexer)
# ==============================================================================
@_triton_jit
def _fused_bf16_fp32_linear_fwd(
    X_ptr, W_ptr, Y_ptr,
    S, D: tl.constexpr, N_OUT: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    rn = tl.arange(0, N_OUT)
    rk = tl.arange(0, BK)
    for m0 in range(pid * BM, S, npg * BM):
        rm = m0 + tl.arange(0, BM)
        acc = tl.zeros([BM, N_OUT], dtype=tl.float32)
        for k0 in range(0, D, BK):
            x_blk = tl.load(X_ptr + rm[:, None] * D + (k0 + rk[None, :])).to(tl.float32)
            w_blk = tl.load(W_ptr + rn[None, :] * D + (k0 + rk[:, None]))
            acc += tl.dot(x_blk, w_blk)
        tl.store(Y_ptr + rm[:, None] * N_OUT + rn[None, :], acc)


@_triton_jit
def _fused_bf16_fp32_linear_bwd_dx(
    GY_ptr, W_ptr, DX_ptr,
    S, D: tl.constexpr, N_OUT: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    rn = tl.arange(0, N_OUT)
    rk = tl.arange(0, BK)
    for m0 in range(pid * BM, S, npg * BM):
        rm = m0 + tl.arange(0, BM)
        gy_blk = tl.load(GY_ptr + rm[:, None] * N_OUT + rn[None, :])
        for k0 in range(0, D, BK):
            w_blk = tl.load(W_ptr + rn[:, None] * D + (k0 + rk[None, :]))
            dx_blk = tl.dot(gy_blk, w_blk)
            tl.store(DX_ptr + rm[:, None] * D + (k0 + rk[None, :]), dx_blk.to(tl.bfloat16))


@_triton_jit
def _fused_bf16_fp32_linear_bwd_dw(
    GY_ptr, X_ptr, DW_ptr,
    S, D: tl.constexpr, N_OUT: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    n_kblks = D // BK
    rn = tl.arange(0, N_OUT)
    rk = tl.arange(0, BK)
    for kb in range(pid, n_kblks, npg):
        k0 = kb * BK
        acc = tl.zeros([N_OUT, BK], dtype=tl.float32)
        for m0 in range(0, S, BM):
            rm = m0 + tl.arange(0, BM)
            gy_t = tl.load(GY_ptr + rm[None, :] * N_OUT + rn[:, None])
            x_blk = tl.load(X_ptr + rm[:, None] * D + (k0 + rk[None, :])).to(tl.float32)
            acc += tl.dot(gy_t, x_blk)
        tl.store(DW_ptr + rn[:, None] * D + (k0 + rk[None, :]), acc)


class _FusedBF16ToFP32Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor):
        x_c = x.contiguous()
        w_c = w.contiguous()
        S_len, D_len = x_c.shape
        N_out = w_c.shape[0]
        y = torch.empty((S_len, N_out), dtype=torch.float32, device=x_c.device)
        _fused_bf16_fp32_linear_fwd[(64,)](x_c, w_c, y, S_len, D=D_len, N_OUT=N_out, BM=64, BK=256)
        ctx.save_for_backward(x_c, w_c)
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        gy_c = gy.contiguous()
        S_len, D_len = x_c.shape
        N_out = w_c.shape[0]
        dx = torch.empty_like(x_c) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(w_c) if ctx.needs_input_grad[1] else None
        if dx is not None:
            _fused_bf16_fp32_linear_bwd_dx[(64,)](gy_c, w_c, dx, S_len, D=D_len, N_OUT=N_out, BM=64, BK=256)
        if dw is not None:
            _fused_bf16_fp32_linear_bwd_dw[(48,)](gy_c, x_c, dw, S_len, D=D_len, N_OUT=N_out, BM=128, BK=128)
        return dx, dw


def fused_bf16_to_fp32_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return _FusedBF16ToFP32Linear.apply(x, w)


# ==============================================================================
# 5. Fused Dual Linear (Q_A + KV_A) & Fused Gate+Up+SwiGLU
# ==============================================================================
class _FusedDualLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor):
        n1 = w1.shape[0]
        w_cat = torch.cat((w1, w2), dim=0)
        y = F.linear(x, w_cat)
        ctx.save_for_backward(x, w_cat)
        ctx.n1 = n1
        return y[..., :n1], y[..., n1:]

    @staticmethod
    def backward(ctx, gy1: torch.Tensor, gy2: torch.Tensor):
        x, w_cat = ctx.saved_tensors
        n1 = ctx.n1
        gy = torch.cat((gy1, gy2), dim=-1)
        dx = torch.matmul(gy, w_cat)
        dw_cat = torch.matmul(gy.reshape(-1, gy.shape[-1]).t(), x.reshape(-1, x.shape[-1]))
        return dx, dw_cat[:n1].contiguous(), dw_cat[n1:].contiguous()


class _FusedGateUpSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor):
        n = wg.shape[0]
        w_cat = torch.cat((wg, wu), dim=0)
        gu = F.linear(x, w_cat)
        out = torch_npu.npu_swiglu(gu, dim=-1)
        ctx.save_for_backward(x, w_cat, gu)
        ctx.n = n
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w_cat, gu = ctx.saved_tensors
        n = ctx.n
        d_gu = torch_npu.npu_swiglu_backward(grad_out, gu, dim=-1)
        dx = torch.matmul(d_gu, w_cat)
        dw_cat = torch.matmul(d_gu.reshape(-1, d_gu.shape[-1]).t(), x.reshape(-1, x.shape[-1]))
        return dx, dw_cat[:n].contiguous(), dw_cat[n:].contiguous()


def fused_dual_linear(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor):
    return _FusedDualLinear.apply(x, w1, w2)


def fused_gate_up_swiglu(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor) -> torch.Tensor:
    return _FusedGateUpSwiGLU.apply(x, wg, wu)


# ==============================================================================
# 6. Bit-Exact Single-Kernel Fused IdxPartialRoPE + Hadamard128
# ==============================================================================
_HADAMARD_128_CACHE = {}


def _get_hadamard_128(device: torch.device) -> torch.Tensor:
    key = str(device)
    hit = _HADAMARD_128_CACHE.get(key)
    if hit is not None:
        return hit
    m = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while m.shape[0] < 128:
        m = torch.cat((torch.cat((m, m), dim=1), torch.cat((m, -m), dim=1)), dim=0)
    m = (m * (128.0 ** -0.5)).contiguous()
    _HADAMARD_128_CACHE[key] = m
    return m


@_triton_jit
def _idx_rope_hadamard_fwd_kernel(
    X_i32_ptr, X_ptr, Cos_ptr, Sin_ptr, H_ptr, Y_ptr,
    S, N_HEADS: tl.constexpr, stride_cs, stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    chunk = (S + npg - 1) // npg
    s0 = pid * chunk
    s1 = tl.minimum(s0 + chunk, S)
    rd = tl.arange(0, 128)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)
    h0 = tl.load(H_ptr + r32[:, None] * 128 + rd[None, :])
    h1 = tl.load(H_ptr + (32 + r32[:, None]) * 128 + rd[None, :])
    h2 = tl.load(H_ptr + (64 + r64[:, None]) * 128 + rd[None, :])
    rh = tl.arange(0, N_HEADS)
    for s in range(s0, s1):
        c = tl.load(Cos_ptr + s * stride_cs + r32).to(tl.float32)
        sn = tl.load(Sin_ptr + s * stride_ss + r32).to(tl.float32)
        base_i32 = (s * N_HEADS + rh[:, None]) * 64 + r32[None, :]
        pair = tl.load(X_i32_ptr + base_i32)
        xe = ((pair & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        xo = (pair & (-65536)).to(tl.float32, bitcast=True)
        ye = (xe * c[None, :] - xo * sn[None, :]).to(tl.bfloat16).to(tl.float32)
        yo = (xo * c[None, :] + xe * sn[None, :]).to(tl.bfloat16).to(tl.float32)
        base = (s * N_HEADS + rh[:, None]) * 128
        xn = tl.load(X_ptr + base + (64 + r64[None, :])).to(tl.float32)
        out = tl.dot(ye, h0) + tl.dot(yo, h1) + tl.dot(xn, h2)
        tl.store(Y_ptr + base + rd[None, :], out.to(tl.bfloat16))


@_triton_jit
def _idx_rope_hadamard_bwd_kernel(
    GY_ptr, Cos_ptr, Sin_ptr, H_ptr, DX_ptr,
    S, N_HEADS: tl.constexpr, stride_cs, stride_ss,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    chunk = (S + npg - 1) // npg
    s0 = pid * chunk
    s1 = tl.minimum(s0 + chunk, S)
    rd = tl.arange(0, 128)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)
    h0 = tl.load(H_ptr + rd[:, None] * 128 + r32[None, :])
    h1 = tl.load(H_ptr + rd[:, None] * 128 + (32 + r32[None, :]))
    h2 = tl.load(H_ptr + rd[:, None] * 128 + (64 + r64[None, :]))
    rh = tl.arange(0, N_HEADS)
    for s in range(s0, s1):
        c = tl.load(Cos_ptr + s * stride_cs + r32).to(tl.float32)
        sn = tl.load(Sin_ptr + s * stride_ss + r32).to(tl.float32)
        base = (s * N_HEADS + rh[:, None]) * 128
        gy = tl.load(GY_ptr + base + rd[None, :]).to(tl.float32)
        g_ye = tl.dot(gy, h0).to(tl.bfloat16).to(tl.float32)
        g_yo = tl.dot(gy, h1).to(tl.bfloat16).to(tl.float32)
        g_n = tl.dot(gy, h2).to(tl.bfloat16)
        g_xe = (g_ye * c[None, :] + g_yo * sn[None, :]).to(tl.bfloat16)
        g_xo = (g_yo * c[None, :] - g_ye * sn[None, :]).to(tl.bfloat16)
        tl.store(DX_ptr + base + (r32[None, :] * 2), g_xe)
        tl.store(DX_ptr + base + (r32[None, :] * 2 + 1), g_xo)
        tl.store(DX_ptr + base + (64 + r64[None, :]), g_n)


class _FusedIdxRopeHadamard(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor):
        x_c = x.contiguous()
        c_c = cos_half if cos_half.stride(-1) == 1 else cos_half.contiguous()
        s_c = sin_half if sin_half.stride(-1) == 1 else sin_half.contiguous()
        _, S_len, H_cnt, _ = x_c.shape
        h_mat = _get_hadamard_128(x_c.device)
        y = torch.empty_like(x_c)
        _idx_rope_hadamard_fwd_kernel[(64,)](
            x_c.view(torch.int32), x_c, c_c, s_c, h_mat, y,
            S_len, N_HEADS=H_cnt, stride_cs=c_c.stride(0), stride_ss=s_c.stride(0),
        )
        ctx.save_for_backward(c_c, s_c)
        ctx.H_cnt = H_cnt
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        c_c, s_c = ctx.saved_tensors
        gy_c = gy.contiguous()
        S_len = gy_c.shape[1]
        h_mat = _get_hadamard_128(gy_c.device)
        dx = torch.empty_like(gy_c)
        _idx_rope_hadamard_bwd_kernel[(64,)](
            gy_c, c_c, s_c, h_mat, dx,
            S_len, N_HEADS=ctx.H_cnt, stride_cs=c_c.stride(0), stride_ss=s_c.stride(0),
        )
        return dx, None, None


def fused_idx_rope_hadamard(x: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor) -> torch.Tensor:
    return _FusedIdxRopeHadamard.apply(x, cos_half, sin_half)
