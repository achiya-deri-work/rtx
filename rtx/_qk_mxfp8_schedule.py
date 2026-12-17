"""Schedule IDs shared by the projected kernels, autograd and offline tuner."""

SCHEDULES = ("baseline", "reuse", "reuse_three_stages", "reuse_alternate",
             "kv_scores", "wide_dq", "wide_dq_zero", "encoder_mha64", "square_panels")

ENCODER = 7
PANELS = 8
PAIRED = (ENCODER, PANELS)
FUSED_ZERO = (6, *PAIRED)
WIDE_DQ = (5, *FUSED_ZERO)


def supports_panels(heads, kv_heads, width, batch, bound, tokens):
    """Only scalar metadata. Offsets stay on device and may change on replay."""
    return (heads == 8 and kv_heads in (2, 8) and width in (64, 128)
            and 1 <= batch <= 64 and 1 <= bound <= 8192 and 0 < tokens <= batch * bound)
