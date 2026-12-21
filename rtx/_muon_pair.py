"""Shared FP32 constants for the experimental two-step Muon polynomial."""

import struct

COEFFICIENTS = (3.4445, -4.775, 2.0315)
# Monic quadratics H and V, auxiliary S and W, then Q. Round the scalars
# once, including for the exact-rational proof of the represented polynomial.
PAIR = tuple(
    struct.unpack("f", struct.pack("f", v))[0]
    for v in (
        5 * COEFFICIENTS[1] / (6 * COEFFICIENTS[2]),
        0.5,
        1.2558600592748674,
        0.5622225534178241,
        -0.34310358456260687,
        -0.5918360064287604,
        -0.4697320134075603,
        0.2796305385786394,
        -0.003736643357534954,
        -0.0146356700077726,
        -0.014539636589051984,
        COEFFICIENTS[2] ** 6,
        -0.9506477834114693,
        2.036860020983753,
    )
)

# Same coefficient order as PAIR. Removing W's G and H operands lets the
# diagonal shift run entirely in registers after the squared product.
DIAGONAL = (
    -1.958088137233462,
    0.4011766112838865,
    1.473085998572043,
    0.5660957331971831,
    -0.20030297182050716,
    -0.6407740544095523,
    -0.47470858565030266,
    0.19860124466626192,
    0.0,
    0.0,
    -0.019927407970850533,
    70.22333457773226,
    -0.8997693243307129,
    2.017574546836595,
)
# This variant also removes the residual G read from the dense Q stage.
NO_Q_GRAM = (
    -1.9621915000021144,
    0.4839672018785867,
    1.3671168192171952,
    0.6848135639373748,
    -0.42647052440985056,
    -0.7233020102703742,
    -0.7165177851934658,
    0.5237556907381223,
    0.0,
    0.05430621675529534,
    0.021765974545399486,
    68.42511466347398,
    0.0,
    1.2104082669478748,
)
PAIR_FITS = {
    "current": PAIR,
    "diagonal": tuple(struct.unpack("f", struct.pack("f", v))[0] for v in DIAGONAL),
    "no_q_gram": tuple(struct.unpack("f", struct.pack("f", v))[0] for v in NO_Q_GRAM),
}
