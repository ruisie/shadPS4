# SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
add_library(shadps4_mesa_tessellator STATIC tessellator.cpp)
target_include_directories(shadps4_mesa_tessellator PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(shadps4_mesa_tessellator PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(shadps4_mesa_tessellator PRIVATE /WX- /fp:precise)
else()
    target_compile_options(shadps4_mesa_tessellator PRIVATE -Wno-error -fno-fast-math -fno-strict-aliasing)
endif()
