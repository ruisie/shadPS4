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

// Conservative alias-independent LDS dependency tracker. Atomic operations
// participate in both directions. Any write conflicts with an outstanding
// read or write; adjacent reads may share an ordering interval.
enum class LdsAccess { None, Read, Write, ReadWrite };

class LdsHazards {
public:
    bool Observe(LdsAccess access) {
        if (access == LdsAccess::None) {
            return false;
        }
        const bool reads = access == LdsAccess::Read || access == LdsAccess::ReadWrite;
        const bool writes = access == LdsAccess::Write || access == LdsAccess::ReadWrite;
        const bool barrier = (reads && pending_write) ||
                             (writes && (pending_read || pending_write));
        if (barrier) {
            Reset();
        }
        pending_read |= reads;
        pending_write |= writes;
        return barrier;
    }

    bool Pending() const {
        return pending_read || pending_write;
    }

    void Reset() {
        pending_read = pending_write = false;
    }

private:
    bool pending_read{};
    bool pending_write{};
};

} // namespace Shader
