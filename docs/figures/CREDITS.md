# Third-party content in this directory

Almost everything here is generated from this repository's own code and synthetic
content and carries the repository's licence. **One file does not**, and this
note is the carve-out.

## `17_fisheye_frame.png` — CC BY-NC-SA 4.0

Reproduces pixels from a frame of the **FishEye8K** dataset.

- **Source:** FishEye8K — a benchmark and dataset for fisheye camera object
  detection. Gochoo, Munkhjargal et al., CVPR 2023 Workshops.
  [arXiv:2305.17449](https://arxiv.org/abs/2305.17449)
- **Obtained from:** [`Voxel51/fisheye8k`](https://huggingface.co/datasets/Voxel51/fisheye8k)
  on the Hugging Face Hub
- **Frame:** `camera10_A_0.png`, converted to 8-bit luma, with the fitted disc
  drawn over it
- **Licence:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
  — Attribution, **NonCommercial**, ShareAlike

### What that means for anyone using this repository

The NonCommercial clause applies to this file and to anything derived from it.
It does **not** apply to the code, which carries the repository's own licence and
is unaffected.

If this repository is (or becomes) licensed under a permissive licence such as
Apache-2.0, note that Apache grants commercial use and CC BY-NC-SA withholds it.
The two cannot both cover the same file. This file is therefore **excluded from
the repository's licence grant** and is redistributed solely under CC BY-NC-SA
4.0, as that licence permits. Anyone needing an unencumbered tree can delete it;
nothing in the code depends on it, and `scripts/run_fisheye_demo.py --figures`
regenerates it on demand.

### Everything else in this directory

Figures `01`–`16` contain no third-party content. The fisheye ones (`12`–`16`)
are computed from the **fitted lens model** — four numbers, `(cx, cy, R,
θ_max)` — and from **aggregate measurements** such as compression ratios and
PSNR values. They reproduce no source pixels and are not derivative works of the
FishEye8K imagery.
