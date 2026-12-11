#!/usr/bin/env python3
"""ggml reference quantizers (no importance matrix) in numpy float32, for the Python model converters.

  quant_q5_1(x)  x float32 [rows, K], K % 32 == 0  -> bytes   (ggml quantize_row_q5_1_ref)
  quant_q4_k(x)  x float32 [rows, K], K % 256 == 0 -> bytes   (ggml quantize_row_q4_K_ref, make_qkx2_quants)
  quant_iq4_nl(x) x float32 [rows, K], K % 32 == 0 -> bytes   (ggml quantize_row_iq4_nl_ref: no imatrix, ntry 7)
  quant_q5_k(x)  x float32 [rows, K], K % 256 == 0 -> bytes   (ggml quantize_row_q5_K_ref, make_qkx2_quants nmax 31)
  quant_q6_k(x)  x float32 [rows, K], K % 256 == 0 -> bytes   (ggml quantize_row_q6_K_ref, make_qx_quants nmax 32)
  dequant_q5_1 / dequant_q4_k / dequant_iq4_nl                   (ggml dequantize_row_*)
  dequant_q5_k / dequant_q6_k / dequant_q8_0                     (published packs' experts; Q5_K/Q6_K also ours)

The algorithms are ggml's reference ones, vectorised over blocks. Rounding is RNE like ggml's nearest_int for the
scale search and truncation of (x + 0.5) for Q5_1, as in ggml. Sums are numpy reductions, so a block whose choice sits
on a float tie may pick another (equally valid) encoding than the C code: the bytes are a valid Q4_K / Q5_1 stream,
they are not claimed byte-identical to ggml. Stdlib + numpy.
"""
import numpy as np

QK_K = 256


def _rint(x):
    return np.rint(x.astype(np.float32)).astype(np.int32)


# ----------------------------------------------------------------------------- Q5_1
def quant_q5_1(x):
    rows, k = x.shape
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    mn, mx = b.min(1), b.max(1)
    d = (mx - mn) / np.float32(31)
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
    q = ((b - mn[:, None]) * idv[:, None] + np.float32(0.5)).astype(np.uint8)  # (uint8_t)(x + 0.5f)
    lo, hi = q[:, :16], q[:, 16:]
    qs = (lo & 0x0F) | ((hi & 0x0F) << 4)
    bits = np.concatenate([(lo >> 4) & 1, (hi >> 4) & 1], axis=1).astype(np.uint32)
    qh = (bits << np.arange(32, dtype=np.uint32)[None, :]).sum(1).astype(np.uint32)
    out = np.empty((b.shape[0], 24), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = mn.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 4:8] = qh.view(np.uint8).reshape(-1, 4)
    out[:, 8:] = qs
    return out.tobytes()


def dequant_q5_1(raw, rows, k):
    b = np.frombuffer(raw, np.uint8).reshape(-1, 24)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    m = b[:, 2:4].copy().view(np.float16).astype(np.float32)
    qh = b[:, 4:8].copy().view(np.uint32)
    qs = b[:, 8:]
    hb = ((qh >> np.arange(32, dtype=np.uint32)[None, :]) & 1).astype(np.uint8)
    q = np.concatenate([(qs & 0x0F) | (hb[:, :16] << 4), (qs >> 4) | (hb[:, 16:] << 4)], axis=1)
    return (q.astype(np.float32) * d + m).reshape(rows, k)


# ----------------------------------------------------------------------------- Q4_K
def _make_qkx2(X, W, nmax=15, rmin=-1.0, rdelta=0.1, nstep=20):
    """ggml make_qkx2_quants over rows of X [B, 32] with weights W: returns (scale, the_min, L)."""
    f = np.float32
    mn = np.minimum(X.min(1), f(0))
    mx = X.max(1)
    flat = mx == mn
    sum_w = W.sum(1)
    sum_x = (W * X).sum(1)
    rng = np.where(flat, f(1), mx - mn).astype(f)
    iscale = f(nmax) / rng
    scale = (f(1) / iscale).astype(f)
    L = np.clip(_rint(iscale[:, None] * (X - mn[:, None])), 0, nmax)
    best = (W * (scale[:, None] * L + mn[:, None] - X) ** 2).sum(1)
    for step in range(nstep + 1):
        isc = (f(rmin) + f(rdelta) * f(step) + f(nmax)) / rng
        La = np.clip(_rint(isc[:, None] * (X - mn[:, None])), 0, nmax).astype(f)
        sl, sl2, sxl = (W * La).sum(1), (W * La * La).sum(1), (W * La * X).sum(1)
        D = sum_w * sl2 - sl * sl
        ok = D > 0
        Ds = np.where(ok, D, f(1))
        ts = (sum_w * sxl - sum_x * sl) / Ds
        tm = (sl2 * sum_x - sl * sxl) / Ds
        pos = tm > 0
        tm = np.where(pos, f(0), tm)
        ts = np.where(pos, sxl / np.where(sl2 > 0, sl2, f(1)), ts)
        mad = (W * (ts[:, None] * La + tm[:, None] - X) ** 2).sum(1)
        upd = ok & (mad < best)
        L = np.where(upd[:, None], La.astype(np.int32), L)
        best = np.where(upd, mad, best)
        scale = np.where(upd, ts, scale).astype(f)
        mn = np.where(upd, tm, mn).astype(f)
    scale = np.where(flat, f(0), scale)
    L = np.where(flat[:, None], 0, L)
    return scale, -mn, L


def quant_q4_k(x):
    rows, k = x.shape
    if k % QK_K:
        raise ValueError("Q4_K needs K % 256 == 0")
    xb = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 8, 32)  # [blocks, sub, 32]
    nb = xb.shape[0]
    X = xb.reshape(-1, 32)
    av = np.sqrt((X * X).sum(1) / np.float32(32))
    W = av[:, None] + np.abs(X)
    sc, mins, _ = _make_qkx2(X, W)
    sc, mins = sc.reshape(nb, 8), mins.reshape(nb, 8)
    max_scale, max_min = sc.max(1), mins.max(1)
    with np.errstate(divide="ignore"):
        inv_s = np.where(max_scale > 0, np.float32(63) / max_scale, 0).astype(np.float32)
        inv_m = np.where(max_min > 0, np.float32(63) / max_min, 0).astype(np.float32)
    ls = np.minimum(63, _rint(inv_s[:, None] * sc)).astype(np.uint8)
    lm = np.minimum(63, _rint(inv_m[:, None] * mins)).astype(np.uint8)
    scales = np.zeros((nb, 12), dtype=np.uint8)
    scales[:, 0:4] = ls[:, 0:4]
    scales[:, 4:8] = lm[:, 0:4]
    scales[:, 8:12] = (ls[:, 4:8] & 0x0F) | ((lm[:, 4:8] & 0x0F) << 4)
    scales[:, 0:4] |= (ls[:, 4:8] >> 4) << 6
    scales[:, 4:8] |= (lm[:, 4:8] >> 4) << 6
    d16 = (max_scale / np.float32(63)).astype(np.float16)
    m16 = (max_min / np.float32(63)).astype(np.float16)
    d_sub = d16.astype(np.float32)[:, None] * ls.astype(np.float32)
    m_sub = m16.astype(np.float32)[:, None] * lm.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        Lq = _rint((xb + m_sub[:, :, None]) / np.where(d_sub == 0, 1, d_sub)[:, :, None])
    Lq = np.where((d_sub == 0)[:, :, None], 0, np.clip(Lq, 0, 15)).astype(np.uint8)
    Lq = Lq.reshape(nb, 4, 2, 32)  # 64-value groups: low nibble = first 32, high = second 32
    qs = (Lq[:, :, 0, :] | (Lq[:, :, 1, :] << 4)).reshape(nb, 128)
    out = np.empty((nb, 144), dtype=np.uint8)
    out[:, 0:2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = m16.view(np.uint8).reshape(-1, 2)
    out[:, 4:16] = scales
    out[:, 16:] = qs
    return out.tobytes()


def _k4_pack_scales(ls, lm):
    """The 12 scale bytes of a Q4_K / Q5_K block from 6-bit sub-block scales ls and mins lm [nb, 8]."""
    scales = np.zeros((ls.shape[0], 12), dtype=np.uint8)
    scales[:, 0:4] = ls[:, 0:4] | ((ls[:, 4:8] >> 4) << 6)
    scales[:, 4:8] = lm[:, 0:4] | ((lm[:, 4:8] >> 4) << 6)
    scales[:, 8:12] = (ls[:, 4:8] & 0x0F) | ((lm[:, 4:8] & 0x0F) << 4)
    return scales


def quant_q5_k(x):
    """ggml quantize_row_q5_K_ref: block 176 bytes = d, dmin (f16), scales[12], qh[32], qs[128]; sub-block scales from
    make_qkx2_quants(nmax 31, rmin -0.5, rdelta 0.1, nstep 15) with weights av_x + |x|."""
    rows, k = x.shape
    if k % QK_K:
        raise ValueError("Q5_K needs K % 256 == 0")
    xb = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 8, 32)
    nb = xb.shape[0]
    X = xb.reshape(-1, 32)
    av = np.sqrt((X * X).sum(1) / np.float32(32))
    sc, mins, _ = _make_qkx2(X, av[:, None] + np.abs(X), nmax=31, rmin=-0.5, rdelta=0.1, nstep=15)
    sc, mins = sc.reshape(nb, 8), mins.reshape(nb, 8)
    max_scale, max_min = sc.max(1), mins.max(1)
    with np.errstate(divide="ignore"):
        inv_s = np.where(max_scale > 0, np.float32(63) / max_scale, 0).astype(np.float32)
        inv_m = np.where(max_min > 0, np.float32(63) / max_min, 0).astype(np.float32)
    ls = np.minimum(63, _rint(inv_s[:, None] * sc)).astype(np.uint8)
    lm = np.minimum(63, _rint(inv_m[:, None] * mins)).astype(np.uint8)
    d16 = (max_scale / np.float32(63)).astype(np.float16)
    m16 = (max_min / np.float32(63)).astype(np.float16)
    d_sub = d16.astype(np.float32)[:, None] * ls.astype(np.float32)
    m_sub = m16.astype(np.float32)[:, None] * lm.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        Lq = _rint((xb + m_sub[:, :, None]) / np.where(d_sub == 0, 1, d_sub)[:, :, None])
    Lq = np.where((d_sub == 0)[:, :, None], 0, np.clip(Lq, 0, 31)).astype(np.uint8)  # [nb, 8 sub-blocks, 32]
    qh = np.zeros((nb, 32), dtype=np.uint8)
    for g in range(8):                                   # bit g of qh[l] = high bit of value l of sub-block g
        qh |= ((Lq[:, g, :] >> 4) & 1) << g
    lo = (Lq & 0x0F).reshape(nb, 4, 2, 32)
    qs = (lo[:, :, 0, :] | (lo[:, :, 1, :] << 4)).reshape(nb, 128)
    out = np.empty((nb, 176), dtype=np.uint8)
    out[:, 0:2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = m16.view(np.uint8).reshape(-1, 2)
    out[:, 4:16] = _k4_pack_scales(ls, lm)
    out[:, 16:48] = qh
    out[:, 48:] = qs
    return out.tobytes()


def _make_qx(X, nmax=32):
    """ggml make_qx_quants(n, nmax, x, L, rmse_type 1, qw NULL) over rows of X [B, n]: the scale only (weights x^2,
    19 iscale trials -(nmax + 0.1 is) / max, is in -9..9)."""
    f = np.float32
    idx = np.abs(X).argmax(1)
    mx = X[np.arange(X.shape[0]), idx]
    zero = np.abs(mx) < f(1e-15)
    mxs = np.where(zero, f(1), mx).astype(f)
    W = X * X

    def trial(iscale):
        l = np.clip(_rint(iscale[:, None] * X), -nmax, nmax - 1).astype(f)
        return (W * X * l).sum(1), (W * l * l).sum(1)

    sumlx, suml2 = trial((f(-nmax) / mxs).astype(f))
    scale = np.where(suml2 > 0, sumlx / np.where(suml2 > 0, suml2, f(1)), f(0)).astype(f)
    best = scale * sumlx
    for s in range(-9, 10):
        if s == 0:
            continue
        lx, l2 = trial((-(f(nmax) + f(0.1) * f(s)) / mxs).astype(f))
        upd = (l2 > 0) & (lx * lx > best * l2)
        sc = lx / np.where(l2 > 0, l2, f(1))
        scale = np.where(upd, sc, scale).astype(f)
        best = np.where(upd, sc * lx, best).astype(f)
    return np.where(zero, f(0), scale)


def quant_q6_k(x):
    """ggml quantize_row_q6_K_ref: block 210 bytes = ql[128], qh[64], scales[16] (int8), d (f16)."""
    rows, k = x.shape
    if k % QK_K:
        raise ValueError("Q6_K needs K % 256 == 0")
    f = np.float32
    xb = np.ascontiguousarray(x, dtype=f).reshape(-1, 16, 16)  # [blocks, sub-block, 16]
    nb = xb.shape[0]
    sc = _make_qx(xb.reshape(-1, 16)).reshape(nb, 16)
    ia = np.abs(sc).argmax(1)
    max_scale = sc[np.arange(nb), ia]
    empty = np.abs(max_scale) < f(1e-15)
    iscale = np.where(empty, f(0), f(-128) / np.where(empty, f(1), max_scale)).astype(f)
    d16 = np.where(empty, f(0), f(1) / np.where(empty, f(1), iscale)).astype(np.float16)
    ls = np.minimum(127, _rint(iscale[:, None] * sc)).astype(np.int8)
    dsub = d16.astype(f)[:, None] * ls.astype(f)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = _rint(xb / np.where(dsub == 0, f(1), dsub)[:, :, None])
    L = np.where((dsub == 0)[:, :, None], 0, np.clip(L, -32, 31)) + 32
    L = np.where(empty[:, None, None], 0, L).astype(np.uint8).reshape(nb, 2, 4, 32)  # [nb, half, quarter, 32]
    ql = np.empty((nb, 2, 64), dtype=np.uint8)
    ql[:, :, :32] = (L[:, :, 0] & 0x0F) | ((L[:, :, 2] & 0x0F) << 4)
    ql[:, :, 32:] = (L[:, :, 1] & 0x0F) | ((L[:, :, 3] & 0x0F) << 4)
    qh = (L[:, :, 0] >> 4) | ((L[:, :, 1] >> 4) << 2) | ((L[:, :, 2] >> 4) << 4) | ((L[:, :, 3] >> 4) << 6)
    out = np.empty((nb, 210), dtype=np.uint8)
    out[:, 0:128] = ql.reshape(nb, 128)
    out[:, 128:192] = qh.reshape(nb, 64)
    out[:, 192:208] = np.where(empty[:, None], 0, ls).astype(np.int8).view(np.uint8)
    out[:, 208:210] = d16.view(np.uint8).reshape(-1, 2)
    return out.tobytes()


def dequant_q4_k(raw, rows, k):
    b = np.frombuffer(raw, np.uint8).reshape(-1, 144)
    nb = b.shape[0]
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    m = b[:, 2:4].copy().view(np.float16).astype(np.float32)
    s = b[:, 4:16].astype(np.uint16)
    sc = np.empty((nb, 8), np.float32)
    mn = np.empty((nb, 8), np.float32)
    sc[:, 0:4], mn[:, 0:4] = s[:, 0:4] & 63, s[:, 4:8] & 63
    sc[:, 4:8] = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    qs = b[:, 16:].reshape(nb, 4, 32)
    q = np.stack([qs & 0x0F, qs >> 4], axis=2).reshape(nb, 8, 32).astype(np.float32)
    return (q * (d * sc)[:, :, None] - (m * mn)[:, :, None]).reshape(rows, k)


def _k4_scales(s):
    """ggml get_scale_min_k4 for the 8 sub-blocks of a Q4_K / Q5_K block: s = the 12 scale bytes (uint16)."""
    nb = s.shape[0]
    sc = np.empty((nb, 8), np.float32)
    mn = np.empty((nb, 8), np.float32)
    sc[:, 0:4], mn[:, 0:4] = s[:, 0:4] & 63, s[:, 4:8] & 63
    sc[:, 4:8] = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc, mn


def dequant_q5_k(raw, rows, k):
    """ggml dequantize_row_q5_K: block 176 bytes = d, dmin (f16), scales[12], qh[32], qs[128]."""
    b = np.frombuffer(raw, np.uint8).reshape(-1, 176)
    nb = b.shape[0]
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    m = b[:, 2:4].copy().view(np.float16).astype(np.float32)
    sc, mn = _k4_scales(b[:, 4:16].astype(np.uint16))
    qh = b[:, 16:48]                                   # bit g of qh[l] = high bit of value l of sub-block g
    qs = b[:, 48:].reshape(nb, 4, 32)
    lo = np.stack([qs & 0x0F, qs >> 4], axis=2).reshape(nb, 8, 32)
    hi = (qh[:, None, :] >> np.arange(8, dtype=np.uint8)[None, :, None]) & 1
    q = (lo | (hi << 4)).astype(np.float32)
    return (q * (d * sc)[:, :, None] - (m * mn)[:, :, None]).reshape(rows, k)


def dequant_q6_k(raw, rows, k):
    """ggml dequantize_row_q6_K: block 210 bytes = ql[128], qh[64], scales[16] (int8), d (f16)."""
    b = np.frombuffer(raw, np.uint8).reshape(-1, 210)
    nb = b.shape[0]
    ql = b[:, 0:128].reshape(nb, 2, 64)
    qh = b[:, 128:192].reshape(nb, 2, 32)
    sc = b[:, 192:208].copy().view(np.int8).astype(np.float32).reshape(nb, 2, 8)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32)
    q = np.empty((nb, 2, 4, 32), np.int16)
    q[:, :, 0] = (ql[:, :, :32] & 0x0F) | (((qh >> 0) & 3) << 4)
    q[:, :, 1] = (ql[:, :, 32:] & 0x0F) | (((qh >> 2) & 3) << 4)
    q[:, :, 2] = (ql[:, :, :32] >> 4) | (((qh >> 4) & 3) << 4)
    q[:, :, 3] = (ql[:, :, 32:] >> 4) | (((qh >> 6) & 3) << 4)
    q = (q - 32).astype(np.float32).reshape(nb, 2, 4, 2, 16)   # value l of quarter j uses scale is = l // 16 + 2 j
    s = sc.reshape(nb, 2, 4, 2)                                # scale index 2 j + l // 16 within the 128-half
    return (q * (d[:, :, None, None] * s)[..., None]).reshape(rows, k)


def dequant_q8_0(raw, rows, k):
    """ggml dequantize_row_q8_0: block 34 bytes = d (f16), qs[32] (int8)."""
    b = np.frombuffer(raw, np.uint8).reshape(-1, 34)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    return (b[:, 2:].copy().view(np.int8).astype(np.float32) * d).reshape(rows, k)


# ----------------------------------------------------------------------------- IQ4_NL
IQ4NL_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def _iq4nl_index(a):
    """ggml best_index_int8(16, kvalues_iq4nl, a): nearest table value, the lower one wins only when strictly nearer."""
    v = IQ4NL_VALUES
    mu = np.clip(np.searchsorted(v, a, side="right"), 1, 15)
    lower = (a - v[mu - 1]) < (v[mu] - a)
    i = np.where(lower, mu - 1, mu)
    return np.where(a <= v[0], 0, np.where(a >= v[15], 15, i)).astype(np.uint8)


def _quant_iq4_nl_numpy(x):
    """quantize_row_iq4_nl_impl(32, 32, ..., quant_weights=NULL, ntry=7): weights x^2, scale -max/v0, 15 tried
    inverse scales (itry + v0)/max, the weighted least-squares scale of the best, final indices from 1/scale."""
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    w = b * b
    amax_i = np.abs(b).argmax(1)  # first index of the largest |x| (ggml: strict >)
    mx = b[np.arange(b.shape[0]), amax_i]
    live = np.abs(mx) >= np.float32(1e-15)  # GROUP_MAX_EPS
    safe = np.where(live, mx, np.float32(1))
    v0 = IQ4NL_VALUES[0]

    def fit(inv):
        q = IQ4NL_VALUES[_iq4nl_index(inv[:, None] * b)]
        return (w * q * b).sum(1, dtype=np.float32), (w * q * q).sum(1, dtype=np.float32)

    d0 = (-safe / v0).astype(np.float32)
    sqx, sq2 = fit((np.float32(1) / d0).astype(np.float32))
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(sq2 > 0, sqx / sq2, np.float32(0)).astype(np.float32)
    best = (d * sqx).astype(np.float32)
    for itry in range(-7, 8):
        sqx, sq2 = fit(((np.float32(itry) + v0) / safe).astype(np.float32))
        with np.errstate(divide="ignore", invalid="ignore"):
            better = (sq2 > 0) & (sqx * sqx > best * sq2)
            dn = np.where(sq2 > 0, sqx / sq2, np.float32(0)).astype(np.float32)
        d = np.where(better, dn, d)
        best = np.where(better, (dn * sqx).astype(np.float32), best)
    d = np.where(live, d, np.float32(0)).astype(np.float32)
    with np.errstate(divide="ignore"):
        inv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
    L = _iq4nl_index(inv[:, None] * b)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = L[:, :16] | (L[:, 16:] << 4)
    return out.tobytes()


# Private GGUF type. Its bytes are IQ4_NL in a distinct input basis.
GGML_STRIX_H32_IQ4_NL = 201
H32_SIGN_MASK = 0x6A09E667


def h32_transform(x, *, inverse=False):
    """Apply the K32 pack basis, or map decoded weight rows back to input coordinates."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 0 or x.shape[-1] % 32:
        raise ValueError("H32 needs an input width divisible by 32")
    blocks = x.copy(order="C").reshape(-1, 32)
    signs = np.array([-1 if (H32_SIGN_MASK >> i) & 1 else 1 for i in range(32)], dtype=np.float32)
    if not inverse:
        blocks *= signs
    for stride in (1, 2, 4, 8, 16):
        pairs = blocks.reshape(-1, 2, stride)
        lo, hi = pairs[:, 0].copy(), pairs[:, 1]
        pairs[:, 0] = lo + hi
        pairs[:, 1] = lo - hi
    blocks *= np.float32(float.fromhex("0x1.6a09e6p-3"))
    if inverse:
        blocks *= signs
    return blocks.reshape(x.shape)


def quant_h32_iq4_nl(x):
    return quant_iq4_nl(h32_transform(x))


def dequant_h32_iq4_nl(raw, rows, k):
    return h32_transform(dequant_iq4_nl(raw, rows, k), inverse=True)


def dequant_iq4_nl(raw, rows, k):
    b = np.frombuffer(raw, np.uint8).reshape(-1, 18)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    qs = b[:, 2:]
    L = np.concatenate([qs & 0x0F, qs >> 4], axis=1)
    return (IQ4NL_VALUES[L] * d).reshape(rows, k)


# The sequential ggml loop (same float32 order as quantize_row_iq4_nl_impl, so the bytes equal the C reference) is
# compiled with numba when it is installed; numpy's vectorised form above is the fallback (it may break an exact
# tie differently). The PLE table (~20 G elements) needs the compiled loop: numpy runs ~2 s per million elements.
try:
    import numba as _nb
except ImportError:  # pragma: no cover - depends on the host
    _nb = None

if _nb is not None:
    @_nb.njit(cache=False, inline="always")
    def _iq4_idx(a, v):
        if a <= v[0]:
            return 0
        if a >= v[15]:
            return 15
        ml, mu = 0, 15
        while mu - ml > 1:
            mav = (ml + mu) // 2
            if a < v[mav]:
                mu = mav
            else:
                ml = mav
        if a - v[mu - 1] < v[mu] - a:
            return mu - 1
        return mu

    @_nb.njit(parallel=True, cache=False)
    def _iq4_nl_blocks(b, v, d_out, q_out):
        f = np.float32
        for i in _nb.prange(b.shape[0]):
            xb = b[i]
            amax = f(0.0)
            mx = f(0.0)
            for j in range(32):
                ax = abs(xb[j])
                if ax > amax:
                    amax = ax
                    mx = xb[j]
            d = f(0.0)
            if amax >= f(1e-15):
                inv = f(1.0) / f(-mx / v[0])
                sqx = f(0.0)
                sq2 = f(0.0)
                for j in range(32):
                    q = v[_iq4_idx(f(inv * xb[j]), v)]
                    w = f(xb[j] * xb[j])
                    sqx = f(sqx + f(f(w * q) * xb[j]))
                    sq2 = f(sq2 + f(f(w * q) * q))
                d = f(sqx / sq2)
                best = f(d * sqx)
                for itry in range(-7, 8):
                    inv = f(f(f(itry) + v[0]) / mx)
                    sqx = f(0.0)
                    sq2 = f(0.0)
                    for j in range(32):
                        q = v[_iq4_idx(f(inv * xb[j]), v)]
                        w = f(xb[j] * xb[j])
                        sqx = f(sqx + f(f(w * q) * xb[j]))
                        sq2 = f(sq2 + f(f(w * q) * q))
                    if sq2 > f(0.0) and f(sqx * sqx) > f(best * sq2):
                        d = f(sqx / sq2)
                        best = f(d * sqx)
            d_out[i] = d
            inv = f(1.0) / d if d != f(0.0) else f(0.0)
            for j in range(16):
                lo = _iq4_idx(f(inv * xb[j]), v)
                hi = _iq4_idx(f(inv * xb[16 + j]), v)
                q_out[i, j] = np.uint8(lo | (hi << 4))


def set_threads(n):
    """Threads of the compiled loops (numba); a no-op without numba."""
    if _nb is not None:
        _nb.set_num_threads(max(1, min(int(n), _nb.config.NUMBA_NUM_THREADS)))


def quant_iq4_nl(x):
    """ggml quantize_row_iq4_nl_ref (no imatrix, ntry 7): numba sequential loop if available, else numpy."""
    if _nb is None:
        return _quant_iq4_nl_numpy(x)
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    d = np.empty(b.shape[0], dtype=np.float32)
    q = np.empty((b.shape[0], 16), dtype=np.uint8)
    _iq4_nl_blocks(b, IQ4NL_VALUES, d, q)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q
    return out.tobytes()
