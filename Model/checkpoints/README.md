# Release Checkpoints

The best checkpoints from the reference SofaTest run (seed 42) are listed
below. Training logs, intermediate epochs, and complete checkpoint histories
are deliberately excluded from the release.

| File | Purpose | Size | SHA256 |
| --- | --- | ---: | --- |
| `stage1/best/plc.pt` | Best Stage-1 PLC routing parameters | 13,384 bytes | `2b3a6775ba636255f71413c5957e0ed539c70595df6f09d149f31a1db79cf45e` |
| `stage2/best/stage2_model.pt` | Best Stage-2 structural model | 150,419,085 bytes | `f477fc1aca922ebbd4bf9f7573ad8673d3132d42956c46d5949d7b81d727776b` |
| `stage1_mit_native/luminance_library.pt` | Calibrated MiT-native LRL | 54,856,038 bytes | `ea8e5eb42cead777501bfa5156178699e51c9a33e86aa6796301dc7def8d8241` |
| `stage2_mit_native/structural_library.pt` | Calibrated MiT-native SRL | 54,856,047 bytes | `dd10cb898ab63921ac8bbb5721d28badd8c670d4f1af95ac824c50e3f55eab9f` |
| `stage3/best/model.pt` | Best complete Stage-3 model, epoch 19 | 1,231,555,180 bytes | `cd37b9d5c34a197041125307e6b935350afa2118a4372e3293e07ce997373e0e` |

The Stage-2, MiT-native library, and Stage-3 files are intentionally not
included in this Git tree. Upload them to the project's Google Drive release
area and update this file with permanent URLs. The Stage-3 checkpoint contains the
SegMiF model, fusion module, U-Retinex module, PLC state, and calibrated
MiT-native libraries needed for standalone evaluation.
