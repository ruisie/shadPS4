// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstddef>
#include <vector>

namespace Shader {

// Proof state for acyclic, structured selection regions. A divergent selection
// may reconverge at its merge, but an exit or unproved loop permanently loses
// this proof. This tracks host execution participation, not guest EXEC bits.
class WorkgroupConvergence {
public:
    bool IsConverged() const {
        return live && divergent_depth == 0;
    }

    void EnterSelection(bool uniform) {
        selections.push_back(!uniform);
        divergent_depth += !uniform;
    }

    bool LeaveSelection() {
        if (selections.empty()) {
            LoseProof();
            return false;
        }
        divergent_depth -= selections.back();
        selections.pop_back();
        return true;
    }

    void LoseProof() {
        live = false;
    }

    bool IsBalanced() const {
        return selections.empty();
    }

private:
    bool live = true;
    std::size_t divergent_depth = 0;
    std::vector<bool> selections;
};

} // namespace Shader
