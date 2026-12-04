<!-- SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project -->
<!-- SPDX-License-Identifier: GPL-2.0-or-later -->

# Pinned CPU tessellator reference

Microsoft's D3D11 fixed-function reference, MIT-licensed, as distributed by Mesa 25.0.7:
https://gitlab.freedesktop.org/mesa/mesa/-/tree/mesa-25.0.7/src/gallium/auxiliary/tessellator

Mirror used for retrieval: https://github.com/chaotic-cx/mesa-mirror/tree/mesa-25.0.7/src/gallium/auxiliary/tessellator

Upstream Git blob IDs before adaptation:
- tessellator.cpp: 952928b060bcd1f1a535751430f04f0ba072308b
- tessellator.hpp: 592f91b6c8157e28d2501bf76b0859e97c36108e

The original Microsoft notices are retained. Local changes: SPDX metadata,
replacement of Mesa's unreachable helper with std::abort, and initialization
of parity in the constructor (integer mode reads originalParity during Init).
This is a CPU reference geometry provider, not a Liverpool or Neo tessellator
and not proof of PS4 coordinate bits, connectivity, traversal or wave grouping.
The guest-specific factor clamp and Pow2 candidate live outside the imported code.
