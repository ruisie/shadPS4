// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <iostream>
#include "shader_recompiler/workgroup_convergence.h"

int main() {
    using Shader::LdsAccess;
    for (auto a : {LdsAccess::None, LdsAccess::Read, LdsAccess::Write, LdsAccess::ReadWrite}) {
        for (auto b : {LdsAccess::None, LdsAccess::Read, LdsAccess::Write, LdsAccess::ReadWrite}) {
            Shader::LdsHazards hazards;
            assert(!hazards.Observe(a));
            const bool conflict = a != LdsAccess::None && b != LdsAccess::None &&
                                  (a != LdsAccess::Read || b != LdsAccess::Read);
            assert(hazards.Observe(b) == conflict);
            assert(hazards.Pending() == (a != LdsAccess::None || b != LdsAccess::None));
            hazards.Reset();
            assert(!hazards.Pending() && !hazards.Observe(b));
        }
    }

    using Shader::WorkgroupConvergence;
    unsigned checked = 0;
    for (unsigned bits = 0; bits < 256; ++bits) {
        WorkgroupConvergence proof;
        unsigned divergent = 0;
        for (unsigned i = 0; i < 8; ++i) {
            const bool uniform = (bits & (1u << i)) != 0;
            proof.EnterSelection(uniform);
            divergent += !uniform;
            assert(proof.IsConverged() == (divergent == 0));
            ++checked;
        }
        for (unsigned i = 8; i-- > 0;) {
            const bool uniform = (bits & (1u << i)) != 0;
            divergent -= !uniform;
            assert(proof.LeaveSelection());
            assert(proof.IsConverged() == (divergent == 0));
            ++checked;
        }
        assert(proof.IsBalanced());
    }
    WorkgroupConvergence exit;
    exit.EnterSelection(false);
    exit.LoseProof();
    assert(exit.LeaveSelection());
    assert(!exit.IsConverged());
    exit.EnterSelection(true);
    assert(!exit.IsConverged());
    assert(exit.LeaveSelection());
    WorkgroupConvergence malformed;
    assert(!malformed.LeaveSelection());
    assert(!malformed.IsConverged());
    std::cout << "convergence checks: " << checked << '\n';
}
