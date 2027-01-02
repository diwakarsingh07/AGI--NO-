"""Wave 2 Deterministic Domain Verifiers for Sovereign V3.

Covers:
  - mod_008_chem         : Equation balancing (atom conservation), molar mass, PV=nRT, pH/pOH, Nernst, Arrhenius, Gibbs
  - mod_009_bio          : DNA complement, RNA transcription, 64-codon translation, Hardy-Weinberg, Michaelis-Menten, logistic
  - mod_010_materials_nuc: Nuclear Q-value, half-life, SEMF (incl. superheavy Z=114..126), Young's modulus, thermal exp, Bragg
  - mod_011_cs_theory    : Base conversions, two's comp, CIDR subnetting, Master theorem, Dijkstra small graphs, Shannon entropy
  - mod_012_electronics  : Series/parallel R, voltage divider, RC/RL tau, RLC resonance, op-amp gain, dB/SNR, Nyquist
"""
from __future__ import annotations

import heapq
import math
import re
from typing import Any

from .physics_verifier import semf_binding_energy_per_nucleon
from .safe_eval import safe_eval_numeric

R_GAS = 8.314462618
FARADAY = 96485.33212

ATOMIC_MASS: dict[str, float] = {
    "H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999,
    "Na": 22.990, "Mg": 24.305, "Al": 26.982, "S": 32.06,
    "Cl": 35.45, "K": 39.098, "Ca": 40.078, "Fe": 55.845,
}

CODON_TABLE: dict[str, str] = {
    "UUU": "F", "UUC": "F", "UUA": "L", "UUG": "L",
    "CUU": "L", "CUC": "L", "CUA": "L", "CUG": "L",
    "AUU": "I", "AUC": "I", "AUA": "I", "AUG": "M",
    "GUU": "V", "GUC": "V", "GUA": "V", "GUG": "V",
    "UCU": "S", "UCC": "S", "UCA": "S", "UCG": "S",
    "CCU": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACU": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCU": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "UAU": "Y", "UAC": "Y", "UAA": "*", "UAG": "*",
    "CAU": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAU": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAU": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "UGU": "C", "UGC": "C", "UGA": "*", "UGG": "W",
    "CGU": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGU": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGU": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

DNA_COMP = str.maketrans("ACGT", "TGCA")
DNA_TO_RNA = str.maketrans("ACGT", "UGCA")


def _close_rel(a: float, b: float, tol: float = 1e-2) -> bool:
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return False
    return abs(a - b) / max(1.0, abs(a), abs(b)) <= tol


def _parse_formula(formula: str) -> dict[str, int]:
    """Parse simple chemical formula like 'H2O' or 'CO2' or 'Fe2O3' into element counts."""
    counts: dict[str, int] = {}
    for el, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", formula.strip()):
        if not el:
            continue
        counts[el] = counts.get(el, 0) + (int(cnt) if cnt else 1)
    return counts


def parse_equation_atoms(side: str) -> dict[str, int]:
    """Count total atoms on one side of a chemical equation, e.g. '2 H2 + O2'."""
    total: dict[str, int] = {}
    for term in side.split("+"):
        t = term.strip()
        if not t:
            continue
        m = re.fullmatch(r"(\d*)\s*([A-Za-z0-9]+)", t)
        if not m:
            raise ValueError(f"Bad chemical term: {t}")
        coeff = int(m.group(1)) if m.group(1) else 1
        if coeff <= 0:
            raise ValueError(f"Non-positive coefficient: {coeff}")
        atoms = _parse_formula(m.group(2))
        if not atoms:
            raise ValueError(f"Empty formula: {m.group(2)}")
        for el, cnt in atoms.items():
            total[el] = total.get(el, 0) + coeff * cnt
    return total


def _extract_species(side: str) -> set[str]:
    """Extract chemical species formulas ignoring leading stoichiometric coefficients."""
    species: set[str] = set()
    for term in side.split("+"):
        t = term.strip()
        if not t:
            continue
        m = re.fullmatch(r"(?:\d*\s*)?([A-Za-z0-9]+)", t)
        if not m:
            raise ValueError(f"Bad chemical term: {t}")
        species.add(m.group(1))
    return species


def verify_chem(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify chemistry equations (atom conservation + species fidelity) and thermo steps."""
    try:
        if task == "balance_eq":
            if "->" not in rhs:
                return {"valid": False, "reason": "missing_arrow"}
            left_s, right_s = rhs.split("->", 1)
            a_in = parse_equation_atoms(left_s)
            a_out = parse_equation_atoms(right_s)
            if not a_in or a_in != a_out:
                return {"valid": False, "reason": f"atom_imbalance:{a_in}!={a_out}"}
            if "->" in lhs:
                lhs_clean = re.sub(r"^\(\d+x\)\s*", "", lhs.strip())
                l_in, l_out = lhs_clean.split("->", 1)
                if _extract_species(l_in) != _extract_species(left_s) or _extract_species(l_out) != _extract_species(right_s):
                    return {"valid": False, "reason": "species_mismatch_vs_input"}
            return {"valid": True, "reason": "ok", "atoms": a_in}

        rval = float(rhs.strip())
        env: dict[str, Any] = {
            "log": math.log, "log10": math.log10, "exp": math.exp,
            "sqrt": math.sqrt, "R": R_GAS, "F": FARADAY,
        }
        lval = safe_eval_numeric(lhs, env)
        if task in {"pH", "pOH"} and not (-2.0 <= lval <= 16.0):
            return {"valid": False, "reason": f"{task}_out_of_range"}
        if task in {"molar_mass", "ideal_gas", "stoichiometry", "arrhenius"} and lval <= 0.0:
            return {"valid": False, "reason": f"non_positive_{task}"}
        ok = _close_rel(lval, rval, tol=1e-2)
        return {"valid": ok, "reason": "ok" if ok else f"mismatch:{lval}!={rval}"}
    except Exception as exc:
        return {"valid": False, "reason": f"chem_error:{exc}"}


# ── mod_009_bio ───────────────────────────────────────────────────────────────

def translate_mrna(seq: str) -> str:
    s = seq.strip().upper()
    if len(s) % 3 != 0 or not re.fullmatch(r"[ACGU]+", s):
        raise ValueError(f"Invalid mRNA sequence: {seq}")
    return "".join(CODON_TABLE[s[i : i + 3]] for i in range(0, len(s), 3))


def verify_bio(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify sequence/genetics/kinetics biology steps."""
    try:
        if task == "dna_complement":
            seq = lhs.strip().upper()
            if not re.fullmatch(r"[ACGT]+", seq):
                return {"valid": False, "reason": "invalid_dna"}
            exp_val = seq.translate(DNA_COMP)
            ok = rhs.strip().upper() == exp_val
            return {"valid": ok, "reason": "ok" if ok else f"expected_{exp_val}"}

        if task == "transcribe_rna":
            seq = lhs.strip().upper()
            if not re.fullmatch(r"[ACGT]+", seq):
                return {"valid": False, "reason": "invalid_dna"}
            exp_val = seq.translate(DNA_TO_RNA)
            ok = rhs.strip().upper() == exp_val
            return {"valid": ok, "reason": "ok" if ok else f"expected_{exp_val}"}

        if task == "translate_codon":
            exp_val = translate_mrna(lhs)
            ok = rhs.strip().upper() == exp_val
            return {"valid": ok, "reason": "ok" if ok else f"expected_{exp_val}"}

        if task == "punnett_ratio":
            # Parse monohybrid cross like "Aa x Aa" and verify exact genotypic ratio
            m = re.fullmatch(r"([A-Za-z]{2})\s*[xX×]\s*([A-Za-z]{2})", lhs.strip())
            if not m:
                return {"valid": False, "reason": "invalid_punnett_cross"}
            p1, p2 = m.group(1), m.group(2)
            if p1.lower() != p2.lower() or p1[0].lower() != p1[1].lower():
                return {"valid": False, "reason": "incompatible_alleles"}
            counts: dict[str, int] = {}
            for a in p1:
                for b in p2:
                    g = "".join(sorted((a, b), key=lambda ch: (ch.islower(), ch)))
                    counts[g] = counts.get(g, 0) + 1
            vals = sorted(counts.values())
            g_div = vals[0]
            for v in vals[1:]:
                g_div = math.gcd(g_div, v)
            exp_ratio = ":".join(str(v // g_div) for v in vals)
            got_parts = [int(x) for x in rhs.strip().split(":")]
            if not got_parts or any(x <= 0 for x in got_parts):
                return {"valid": False, "reason": "invalid_ratio"}
            gg = got_parts[0]
            for v in got_parts[1:]:
                gg = math.gcd(gg, v)
            got_ratio = ":".join(str(v // gg) for v in sorted(got_parts))
            ok = got_ratio == exp_ratio
            return {"valid": ok, "reason": "ok" if ok else f"expected_ratio_{exp_ratio}"}

        rval = float(rhs.strip())
        env: dict[str, Any] = {"exp": math.exp, "sqrt": math.sqrt}
        lval = safe_eval_numeric(lhs, env)
        if task == "hardy_weinberg" and not (0.0 <= lval <= 1.0):
            return {"valid": False, "reason": "hw_prob_out_of_bounds"}
        if task in {"michaelis_menten", "logistic_growth"} and lval < 0.0:
            return {"valid": False, "reason": f"negative_{task}"}
        ok = _close_rel(lval, rval, tol=1e-2)
        return {"valid": ok, "reason": "ok" if ok else f"mismatch:{lval}!={rval}"}
    except Exception as exc:
        return {"valid": False, "reason": f"bio_error:{exc}"}


# ── mod_010_materials_nuc ─────────────────────────────────────────────────────

def verify_materials_nuc(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify nuclear & materials science calculations (SEMF, Q-value, half-life, Bragg, Young, expansion)."""
    try:
        rval = float(rhs.strip())
        if task == "semf_superheavy":
            m = re.fullmatch(r"semf\((\d+),\s*(\d+)\)", lhs.strip())
            if not m:
                return {"valid": False, "reason": "bad_semf_call"}
            z, a = int(m.group(1)), int(m.group(2))
            lval = semf_binding_energy_per_nucleon(z, a)
            ok = _close_rel(lval, rval, tol=1e-3)
            return {"valid": ok, "reason": "ok" if ok else f"semf_mismatch:{lval}!={rval}"}

        env: dict[str, Any] = {
            "sin": math.sin, "radians": math.radians, "log": math.log, "exp": math.exp, "pi": math.pi,
        }
        lval = safe_eval_numeric(lhs, env)
        if task in {"half_life", "bragg_d", "youngs_modulus"} and lval <= 0.0:
            return {"valid": False, "reason": f"non_positive_{task}"}
        ok = _close_rel(lval, rval, tol=1e-2)
        return {"valid": ok, "reason": "ok" if ok else f"mismatch:{lval}!={rval}"}
    except Exception as exc:
        return {"valid": False, "reason": f"materials_nuc_error:{exc}"}


# ── mod_011_cs_theory ─────────────────────────────────────────────────────────

def dijkstra_shortest(edges: list[tuple[int, int, int]], src: int, dst: int) -> int | None:
    adj: dict[int, list[tuple[int, int]]] = {}
    for u, v, w in edges:
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, []).append((u, w))
    pq: list[tuple[int, int]] = [(0, src)]
    dist: dict[int, int] = {src: 0}
    while pq:
        d, u = heapq.heappop(pq)
        if u == dst:
            return d
        if d > dist.get(u, 10**18):
            continue
        for v, w in adj.get(u, []):
            nd = d + w
            if nd < dist.get(v, 10**18):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return None


def verify_cs_theory(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify CS theory: base conversions, two's complement, CIDR, Master theorem, Dijkstra, entropy."""
    try:
        if task in {"dec_to_bin", "dec_to_hex", "dec_to_oct"}:
            n = int(lhs.strip())
            if n < 0:
                return {"valid": False, "reason": "negative_input"}
            exp_s = bin(n)[2:] if task == "dec_to_bin" else (hex(n)[2:].upper() if task == "dec_to_hex" else oct(n)[2:])
            ok = rhs.strip().upper() == exp_s
            return {"valid": ok, "reason": "ok" if ok else f"expected_{exp_s}"}

        if task == "twos_comp":
            m = re.fullmatch(r"twos\((-?\d+),\s*(\d+)\)", lhs.strip())
            if not m:
                return {"valid": False, "reason": "bad_twos_call"}
            val, bits = int(m.group(1)), int(m.group(2))
            if not (-(1 << (bits - 1)) <= val < (1 << (bits - 1))):
                return {"valid": False, "reason": "overflow_for_bitwidth"}
            exp_s = format(val & ((1 << bits) - 1), f"0{bits}b")
            ok = rhs.strip() == exp_s
            return {"valid": ok, "reason": "ok" if ok else f"expected_{exp_s}"}

        if task == "cidr_hosts":
            prefix = int(lhs.strip().lstrip("/"))
            if not (0 <= prefix <= 30):
                return {"valid": False, "reason": "invalid_prefix"}
            exp_hosts = (1 << (32 - prefix)) - 2
            ok = int(rhs.strip()) == exp_hosts
            return {"valid": ok, "reason": "ok" if ok else f"expected_{exp_hosts}"}

        if task == "master_theorem":
            # lhs is "a,b,d" for T(n) = a*T(n/b) + Theta(n^d)
            a, b, d = [float(x.strip()) for x in lhs.split(",")]
            logba = math.log(a, b)
            if abs(logba - d) < 1e-6:
                exp_s = f"O(n^{d:g}*log(n))" if d != 1 else "O(n*log(n))"
            elif logba > d:
                exp_s = f"O(n^{logba:g})" if logba != 1 else "O(n)"
            else:
                exp_s = f"O(n^{d:g})" if d != 1 else "O(n)"
            ok = rhs.strip().replace(" ", "") == exp_s.replace(" ", "")
            return {"valid": ok, "reason": "ok" if ok else f"expected_{exp_s}"}

        if task == "shannon_entropy":
            probs = [float(x.strip()) for x in lhs.split(",")]
            if any(p < 0 for p in probs) or abs(sum(probs) - 1.0) > 1e-3:
                return {"valid": False, "reason": "invalid_probability_dist"}
            ent = -sum(p * math.log2(p) for p in probs if p > 0)
            ok = _close_rel(ent, float(rhs.strip()), tol=1e-2)
            return {"valid": ok, "reason": "ok" if ok else f"expected_{ent:.4f}"}

        if task == "dijkstra_dist":
            # lhs: "[(0,1,4),(1,2,3)]|0->2"
            edges_s, path_s = lhs.split("|")
            src_s, dst_s = path_s.split("->")
            edges = [(int(u), int(v), int(w)) for u, v, w in re.findall(r"\((\d+),\s*(\d+),\s*(\d+)\)", edges_s)]
            dist = dijkstra_shortest(edges, int(src_s.strip()), int(dst_s.strip()))
            if dist is None:
                return {"valid": False, "reason": "unreachable"}
            ok = int(rhs.strip()) == dist
            return {"valid": ok, "reason": "ok" if ok else f"expected_{dist}"}

        return {"valid": False, "reason": f"unknown_cs_task:{task}"}
    except Exception as exc:
        return {"valid": False, "reason": f"cs_error:{exc}"}


# ── mod_012_electronics ───────────────────────────────────────────────────────

def verify_electronics(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify circuit analysis & signal processing numeric formulas."""
    try:
        rval = float(rhs.strip())
        env: dict[str, Any] = {
            "sqrt": math.sqrt, "log10": math.log10, "pi": math.pi,
        }
        lval = safe_eval_numeric(lhs, env)
        if task in {"series_r", "parallel_r", "rc_tau", "rl_tau", "rlc_res_freq", "nyquist_rate"} and lval <= 0.0:
            return {"valid": False, "reason": f"non_positive_{task}"}
        ok = _close_rel(lval, rval, tol=1e-2)
        return {"valid": ok, "reason": "ok" if ok else f"mismatch:{lval}!={rval}"}
    except Exception as exc:
        return {"valid": False, "reason": f"electronics_error:{exc}"}
