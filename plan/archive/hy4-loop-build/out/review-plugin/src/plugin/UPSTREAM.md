# Upstream source

This tree vendors [keptn42/radiance-exl3-oot](https://codeberg.org/keptn42/radiance-exl3-oot)
at tag `exl3-2.4.1-r3.1`, commit `09d77fc18ff38d6928e073b4c6503e548e6fc92a`.
The complete tracked source was copied with `git archive HEAD` from a shallow tag checkout.
See LICENSE and NOTICE for upstream terms and attribution.

The Hy4-flash loop changes are in the architecture plugin, the Hy4 route hooks in
the EXL3 MoE block, and the new loop kernel. The virtual-KV binding pattern, kernel
launch and bf16 conversion patterns, and build-tree/home setup are adapted from
the local `radiance-looped-qfn` tree at `cb5cacc2fa661d747a82ac31737c298e52b572d4`.
