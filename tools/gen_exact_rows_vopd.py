#!/usr/bin/env python3
# Generates src/core/hip_exact_rows_vopd.inc: one 16-row x 4-output x 4-element step of an exact FP32 many-row
# linear (gfx11 wave32) as hand-paired VOPD. Engine-neutral: the caller owns decode, staging and reduction.
#
# Contract kept bit for bit: every accumulator acc(t, r) runs acc = RN(acc + RN(w(t, k) * x(r, k))) for
# k = 0, 1, 2, 3 in this order (separate v_mul_f32 / v_add_f32, no FMA), exactly the C++ form
# `acc = acc + w * x` under -ffp-contract=off. Only the issue schedule changes.
#   mul pair (outputs 2m, 2m + 1 share x(r, k)):
#     X: v_dual_mul_f32 p(2m),     w(2m, k),  x(r, k)
#     Y: v_dual_mul_f32 p(2m + 1), x(r, k),   w(2m + 1, k)
#   add pair (one step later, products of the previous step):
#     X: v_dual_add_f32 acc(2m, r),     acc(2m, r),     p(2m)
#     Y: v_dual_add_f32 acc(2m + 1, r), acc(2m + 1, r), p(2m + 1)
# VGPR banks (register % 4): acc(t, r) = v(128 + 4 r + t) -> bank t; x(r, k) is a ds_load_b128 quad -> bank k;
# w(t, k) -> bank (k + 1 + t % 2) % 4; p(slot, t) -> bank (t + 2) % 4. Every pair is legal (destinations of opposite
# parity, src0 X / src0 Y and vsrc1 X / vsrc1 Y in different banks); each mul pair reads three banks and each add
# pair four distinct banks.
#
# x rows come from LDS at the caller's lane address, row r at byte offset r * row_stride (G * 512 for a G-group
# float4 tile); two 4-row register sets rotate, the next set requested as soon as a set's multiplies are issued.
# Usage: python tools/gen_exact_rows_vopd.py > src/core/hip_exact_rows_vopd.inc
import re
import sys

ACC, XS, W, P = 128, 64, 96, 112
ROWS, OUTS, SET, SLOTS = 16, 4, 4, 2
ROW_STRIDE = 1024  # G = 2 groups of 32 lanes x float4 (the program is built at this stride)
# One function per row stride: the two-group many-row tile (1024 B) and the shared decoded-weight tile (2048 B:
# 4 groups of 32 lanes x float4 per output). RN(a * b) = RN(b * a), so a caller may put decoded weights in the LDS
# role and four activation rows in the register role: acc[4 o + r] += x(r, k) * w(o, k) is the same chain.
STRIDES = (("exact_rows_vopd_16x4", 1024), ("exact_rows_vopd_16x4_s2048", 2048))


def acc(t, r): return ACC + 4 * r + t
def xreg(r, k): return XS + 4 * SET * ((r // SET) % 2) + 4 * (r % SET) + k
def preg(slot, t): return P + 4 * slot + (t + 2) % 4
def w_bank(t, k): return (k + 1 + t % 2) % 4


w_reg, used = {}, {b: 0 for b in range(4)}
for t in range(OUTS):
    for k in range(4):
        b = w_bank(t, k)
        w_reg[(t, k)] = W + 4 * used[b] + b
        used[b] += 1
assert all(v == 4 for v in used.values()), used
assert len(set(w_reg.values())) == 16


def legal(x, y):
    # x, y = (dst, src0, vsrc1)
    assert x[0] % 2 != y[0] % 2, (x, y)
    assert x[1] % 4 != y[1] % 4 and x[2] % 4 != y[2] % 4, (x, y)
    assert x[0] != y[0]


lines = []


def load_set(first):
    for r in range(first, first + SET):
        lines.append(f"ds_load_b128 v[{xreg(r, 0)}:{xreg(r, 3)}], %[lds] offset:{ROW_STRIDE * r}")


steps = []  # (r, k) in issue order: set-major, element k, row
for s in range(ROWS // SET):
    for k in range(4):
        for r in range(SET * s, SET * s + SET):
            steps.append((s, r, k))


def adds(i):
    _, r, _ = steps[i]
    slot = i % SLOTS
    for m in range(OUTS // 2):
        x = (acc(2 * m, r), acc(2 * m, r), preg(slot, 2 * m))
        y = (acc(2 * m + 1, r), acc(2 * m + 1, r), preg(slot, 2 * m + 1))
        legal(x, y)
        assert len({x[1] % 4, x[2] % 4, y[1] % 4, y[2] % 4}) == 4
        lines.append(f"v_dual_add_f32 v{x[0]}, v{x[1]}, v{x[2]} :: v_dual_add_f32 v{y[0]}, v{y[1]}, v{y[2]}")


lines.append("s_waitcnt lgkmcnt(0)")  # no older LDS/SMEM result may satisfy the counts below
load_set(0)
load_set(SET)
sets = ROWS // SET
current = -1
for i, (s, r, k) in enumerate(steps):
    if s != current:
        current = s
        lines.append(f"s_waitcnt lgkmcnt({SET if s + 1 < sets else 0})")
    slot = i % SLOTS
    for m in range(OUTS // 2):
        x = (preg(slot, 2 * m), w_reg[(2 * m, k)], xreg(r, k))
        y = (preg(slot, 2 * m + 1), xreg(r, k), w_reg[(2 * m + 1, k)])
        legal(x, y)
        assert len({x[1] % 4, x[2] % 4, y[2] % 4}) == 3
        lines.append(f"v_dual_mul_f32 v{x[0]}, v{x[1]}, v{x[2]} :: v_dual_mul_f32 v{y[0]}, v{y[1]}, v{y[2]}")
    if i:
        adds(i - 1)
    last_of_set = i + 1 == len(steps) or steps[i + 1][0] != s
    if last_of_set and s + 2 < sets:
        load_set(SET * (s + 2))
adds(len(steps) - 1)

# Every accumulator sees its elements in ascending k (and its own chain only): check the emitted order.
seen = {}
for line in lines:
    if line.startswith("v_dual_add_f32"):
        for half in line.split(" :: "):
            d = int(half.split()[1].strip("v,"))
            seen[d] = seen.get(d, 0) + 1
assert sorted(seen) == [acc(t, r) for r in range(ROWS) for t in range(OUTS)] and set(seen.values()) == {4}

acc_operands = ", ".join(f'"+{{v{acc(t, r)}}}"(acc[{4 * r + t}])' for r in range(ROWS) for t in range(OUTS))
w_operands = ", ".join(f'"{{v{w_reg[(t, k)]}}}"(w[{4 * t + k}])' for t in range(OUTS) for k in range(4))
clobbers = ", ".join(f'"v{r}"' for r in list(range(XS, XS + 8 * SET)) + list(range(P, P + 4 * SLOTS)))
out = sys.stdout
out.write("// Generated by tools/gen_exact_rows_vopd.py; do not edit.\n")
for name, row_stride in STRIDES:
    program = [re.sub(r"offset:(\d+)$", lambda m: f"offset:{int(m.group(1)) // ROW_STRIDE * row_stride}", line)
               for line in lines]
    out.write(f"// acc[4 r + t] += w[4 t + k] * x(r, k), k = 0..3 ascending, x(r) = float4 at lds + r * {row_stride} "
              "(lane address).\n")
    out.write(f"__device__ __forceinline__ void {name}(float (&acc)[64], const float (&w)[16], unsigned lds) {{\n")
    out.write('    STRIX_HIP_RDNA3_ASM(asm volatile("' + "\\n\\t".join(program) + '"\n')
    out.write("        : " + acc_operands + "\n")
    out.write("        : " + w_operands + ", [lds] \"v\"(lds)\n")
    out.write("        : " + clobbers + ', "memory"));\n')
    out.write("}\n")
