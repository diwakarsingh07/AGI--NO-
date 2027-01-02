"""Plug-in deterministic domain verifiers for Sovereign V2.4+ / V3."""
from __future__ import annotations

from typing import Callable, Any

from .wave1_verifier import (
    verify_math_adv,
    verify_logic_sat,
    verify_physics_modern,
    verify_space_astro,
)
from .wave2_verifier import (
    verify_chem,
    verify_bio,
    verify_materials_nuc,
    verify_cs_theory,
    verify_electronics,
)
from .wave3_verifier import (
    verify_code_py_c,
    verify_graphics_3d,
    verify_mechanics_eng,
    verify_robotics_ctrl,
    verify_lean_proof,
)

VERIFY_DISPATCH: dict[str, Callable[[str, str, str], dict[str, Any]]] = {
    "mod_002_math_adv": verify_math_adv,
    "mod_003_logic_sat": verify_logic_sat,
    "mod_006_physics_modern": verify_physics_modern,
    "mod_007_space_astro": verify_space_astro,
    "mod_008_chem": verify_chem,
    "mod_009_bio": verify_bio,
    "mod_010_materials_nuc": verify_materials_nuc,
    "mod_011_cs_theory": verify_cs_theory,
    "mod_012_electronics": verify_electronics,
    "mod_013_code_py_c": verify_code_py_c,
    "mod_014_graphics_3d": verify_graphics_3d,
    "mod_015_mechanics_eng": verify_mechanics_eng,
    "mod_016_robotics_ctrl": verify_robotics_ctrl,
    "mod_004_lean_proof": verify_lean_proof,
}

WAVE_MODULES: dict[int, tuple[str, ...]] = {
    1: ("mod_002_math_adv", "mod_003_logic_sat", "mod_006_physics_modern", "mod_007_space_astro"),
    2: ("mod_008_chem", "mod_009_bio", "mod_010_materials_nuc", "mod_011_cs_theory", "mod_012_electronics"),
    3: ("mod_013_code_py_c", "mod_014_graphics_3d", "mod_015_mechanics_eng", "mod_016_robotics_ctrl", "mod_004_lean_proof"),
}
