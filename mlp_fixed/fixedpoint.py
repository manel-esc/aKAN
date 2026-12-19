"""
Fixed-point helpers for the digital MLP (mlp_fixed/train_mlp_fixed.py), bit-exact with the RTL of mlp_fixed/hw.

Q format [i, f]: a signed two's-complement word with 1 sign bit, i integer bits and f fractional bits (1 + i + f bits;
[1, 14] and [3, 12] are 16-bit words). Integer value q represents q / 2^f; range [-2^(i+f), 2^(i+f) - 1].

Rounding: half away from zero everywhere (float -> integer, and right shifts of the accumulator).
  round_shift(..., mode='half_away')  (v + (v >= 0 ? 2^(s-1) : 2^(s-1) - 1)) >> s   arithmetic shift
  round_shift(..., mode='legacy')     (v + (v >= 0 ? 2^(s-1) : 2^s - 1)) >> s         the original RTL: negative
                                      values are rounded up (ceil), e.g. -1.75 -> -1 instead of -2
Overflow: 'saturate' (clamp to the format) or 'wrap' (keep the low 1 + i + f bits, as the original RTL did when
narrowing the accumulator to the 16-bit pre-activation).
"""
import torch


def q_bits(fmt):
    return 1 + int(fmt[0]) + int(fmt[1])


def q_limits(fmt):
    n = int(fmt[0]) + int(fmt[1])
    return -(1 << n), (1 << n) - 1


def saturate(v, fmt):
    lo, hi = q_limits(fmt)
    return v.clamp(lo, hi)


def wrap(v, fmt):
    b = q_bits(fmt)
    m = 1 << b
    v = torch.remainder(v, m)
    return torch.where(v >= (m >> 1), v - m, v)


def overflow(v, fmt, mode='saturate'):
    return saturate(v, fmt) if mode == 'saturate' else wrap(v, fmt)


def round_half_away(x):
    return torch.where(x >= 0, torch.floor(x + 0.5), torch.ceil(x - 0.5))


def to_int(x, fmt):
    """float -> integer of format fmt (round half away from zero, saturate), int64."""
    q = round_half_away(x.to(torch.float64) * (1 << int(fmt[1])))
    return saturate(q, fmt).to(torch.int64)


def to_float(q, fmt, dtype=torch.float32):
    return q.to(dtype) / (1 << int(fmt[1]))


def round_shift(v, src_frac, dst_frac, mode='half_away'):
    """Integer v with src_frac fractional bits -> dst_frac fractional bits (int64)."""
    s = int(src_frac) - int(dst_frac)
    if s == 0:
        return v
    if s < 0:
        return v << (-s)
    pos = 1 << (s - 1)
    neg = (1 << (s - 1)) - 1 if mode == 'half_away' else (1 << s) - 1
    return (v + torch.where(v >= 0, torch.full_like(v, pos), torch.full_like(v, neg))) >> s


def fake_quant(x, fmt):
    """Quantise-dequantise for QAT: forward = the value of format fmt (round half away, saturate); backward =
    straight-through inside the representable range, zero outside (clipped STE)."""
    lo, hi = q_limits(fmt)
    sc = float(1 << int(fmt[1]))
    xc = x.clamp(lo / sc, hi / sc)
    q = to_float(to_int(x.detach(), fmt), fmt, x.dtype)
    return q + (xc - xc.detach())
