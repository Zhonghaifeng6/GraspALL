# Pretrained Weights

The release uses the following weights. Files larger than GitHub's normal
single-file limit are intentionally not committed. Download them from the
URL supplied by the project maintainer and place them at the exact paths below.

| File | Purpose | Size | SHA256 |
| --- | --- | ---: | --- |
| `mit_b3.pth` | ImageNet MiT-B3 encoder for SegMiF | 178,505,652 bytes | `dd294f28387d7bd0e7d0c4b7a9ccb59e357374dc644351f8a657a133875de991` |
| `uretinex_init_low.pth` | U-Retinex low-light decomposition initialization | 250,453 bytes | `00a8d28ecaff67a79e045b3324bfab57d8ef18236a96a94aa9bcecccbb1f7e2d` |

The U-Retinex file is included in this release. The MiT-B3 file should be
distributed through Google Drive or Git LFS rather than ordinary GitHub
storage, then saved as `pretrained/mit_b3.pth`.
