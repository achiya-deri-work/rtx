# Selective correction study

Does correcting only a subset of the forward projections retain the effect of correcting QKV and O together? Cross three factors (QK jointly, V, O) at two levels each. Compare each of the six intermediate combinations to both endpoints from the [operand study](../protocol.md) and to the MXFP8 projection reference. The V-only and V+O arms test the earlier [V sensitivity finding](../../../qkv_source/README.md). All six decoder layers use the same selection.

Use the original seeds, token stream, optimizer, RMS prenorm and QK RMSNorm. Keep stochastic direct MS-EDEN backward unchanged. Apply the two-sided correction to precisely the selected rows. Compare all arms at step 3,000 and over the final five evaluations (2,600–3,000), with native and common BF16 validation. Treat the four seeds as the units of replication. Average within seed before comparing across seeds. The earlier frozen MXFP8 margins are exploratory here. Include the weakest seed and any inconsistency between the final and late measurements.

For each role group estimate the mean loss change on enabling it over the four settings of the other two groups. Also attribute the total reduction by averaging marginal gains across all six orders of introducing the three groups. The latter contributions sum to the full improvement within each seed. Report absolute differences in loss. An interaction is the change in one group's marginal effect when another group is enabled.

Report additional matrix product arithmetic as a fraction of the uncorrected QKV and O forward GEMMs. Q, K, V and O each have D512 inputs and outputs. Each selected projection adds two D512 products. This excludes packing, decoding, backward and all other model work. This study makes no timing claims.
