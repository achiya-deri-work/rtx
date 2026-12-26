# Does the output precision still matter after averaging?

The [pilot](protocol.md) showed improvements on NVFP4 at seed 711. For seeds 712 and 713, additionally evaluate the same original and averaged NVFP4 parameters under the [shared MXFP8 readout](../finish64/live/README.md). Keep the matched MXFP8 training experiment unchanged. Confirm every original MXFP8 readout against the independent transfer archive. Require unchanged parameter bytes and RNG across each additional score.

Compare native and MXFP8 scores on the same NVFP4 weights to estimate how much of the native loss gap is associated with evaluation precision. Compare the averaged NVFP4 weights to the averaged MXFP8 weights with both evaluated in MXFP8 to measure the remaining training gap. Use five stopping points per seed. This additional diagnostic has two paired seeds per optimizer. Retain the pilot in the original three-seed native and BF16 study only.
