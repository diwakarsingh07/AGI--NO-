"""Universal Frozen Symbolic Tokenizer (~5 KB) with full UTF-8 byte fallback.

Shared permanently across ALL Sovereign specialist Transformers:
  mod_001_math.bin, mod_002_physics.bin, mod_003_chem.bin, mod_004_astro.bin, ...

Guarantees 100.0% lossless round-trip for ANY UTF-8 string (including unseen
symbols like `Z=120 Ubn`, Greek/Unicode, Hindi, or code) via <0x00>..<0xFF> fallback.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


SPECIAL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<SEP>",
    "<Q>",
    "<STEP>",
    "<CHECK>",
    "<OK>",
    "<BACKTRACK>",
    "<FAIL>",
    "<ANS>",
    "<DOMAIN>",
)

ATOMIC_SYMBOLS: tuple[str, ...] = (
    # Domains
    "algebra", "calculus", "discrete", "geometry",
    "physics", "chemistry", "astrophysics", "logic",
    # Math tasks & SymPy keywords
    "expand", "factor", "solve", "solve_quad", "diff", "integrate", "limit",
    "Matrix", "det", "det2", "eigenvals", "Sum", "Product", "binomial",
    "factorial", "gcd", "lcm", "isprime", "mod_pow", "dist", "dot",
    "circle_area", "tri_area", "mid", "sqrt", "cbrt",
    "sin", "cos", "tan", "cot", "sec", "csc",
    "asin", "acos", "atan", "sinh", "cosh", "tanh",
    "exp", "log", "ln", "abs", "simplify", "Rational", "mod",
    "pi", "oo", "True", "False", "None",
    # Common variables / derivation markers
    "lhs=", "rhs=", "try ", "dx", "dy", "dt",
    # Multi-char operators
    "**", "==", "!=", "<=", ">=", "->", "=>", "//", "::",
    # Single-char common math operators & delimiters
    "+", "-", "*", "/", "=", "^", "(", ")", "[", "]", "{", "}", ",", ";", ":", ".",
    " ", "\n",
    # Common digits & single-letter variables
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "x", "y", "z", "t", "n", "k", "r", "a", "b", "c", "m", "v", "E", "F", "P", "V", "T", "R",
    # Physics / chemistry / astrophysics units & constants
    "hbar", "sigma", "alpha", "beta", "gamma", "delta", "theta", "lambda", "omega", "rho",
    "MeV", "GeV", "eV", "kg", "km", "Hz", "Pa", "fm", "mol", "nRT",
    "H2O", "CO2", "NH3", "CH4", "Ubn",
)


class UniversalSymbolicTokenizer:
    """Lossless greedy symbolic tokenizer with byte-level fallback."""

    def __init__(self, extra_tokens: list[str] | None = None) -> None:
        vocab: list[str] = []
        seen: set[str] = set()

        def _add(tok: str) -> None:
            if tok not in seen:
                seen.add(tok)
                vocab.append(tok)

        for t in SPECIAL_TOKENS:
            _add(t)
        for i in range(256):
            _add(f"<0x{i:02x}>")
        for t in ATOMIC_SYMBOLS:
            _add(t)
        if extra_tokens:
            for t in extra_tokens:
                _add(t)

        self.id_to_tok: list[str] = vocab
        self.tok_to_id: dict[str, int] = {t: i for i, t in enumerate(vocab)}

        self.pad_id = self.tok_to_id["<PAD>"]
        self.bos_id = self.tok_to_id["<BOS>"]
        self.eos_id = self.tok_to_id["<EOS>"]
        self.sep_id = self.tok_to_id["<SEP>"]
        self.q_id = self.tok_to_id["<Q>"]
        self.step_id = self.tok_to_id["<STEP>"]
        self.check_id = self.tok_to_id["<CHECK>"]
        self.ok_id = self.tok_to_id["<OK>"]
        self.backtrack_id = self.tok_to_id["<BACKTRACK>"]
        self.fail_id = self.tok_to_id["<FAIL>"]
        self.ans_id = self.tok_to_id["<ANS>"]
        self.byte_offset = len(SPECIAL_TOKENS)

        # Build greedy longest-match regex for specials + multi-char/single-char symbols
        specials_sorted = sorted(SPECIAL_TOKENS, key=len, reverse=True)
        # Exclude single-char tokens from being matched inside identifier tokens blindly?
        # No: decoding is exact literal concatenation, so any greedy match round-trips 100%!
        # Put longer multi-char symbols first so e.g. `binomial` wins over `b`, `**` wins over `*`.
        non_byte_symbols = sorted(
            [t for t in ATOMIC_SYMBOLS if t in self.tok_to_id],
            key=len,
            reverse=True,
        )
        # Keep word tokens boundary-aware so `x` in `ax` still encodes cleanly as `a`, `x`
        # while `exp` wins over `e`, `x`, `p`. Wait: `sin` shouldn't break `single` — acceptable
        # for byte-exact round-trip, and makes scientific expressions ultra-compact!
        combined = specials_sorted + non_byte_symbols
        self._pattern = re.compile("|".join(re.escape(t) for t in combined))
        self.vocab_hash = self._compute_hash()

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_tok)

    def _compute_hash(self) -> str:
        payload = "\n".join(self.id_to_tok).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        pos = 0
        n = len(text)
        while pos < n:
            m = self._pattern.match(text, pos)
            if m:
                ids.append(self.tok_to_id[m.group(0)])
                pos = m.end()
            else:
                # Byte fallback for one codepoint
                ch_bytes = text[pos].encode("utf-8")
                for b in ch_bytes:
                    ids.append(self.byte_offset + b)
                pos += 1
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        out: list[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                out.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if tid < 0 or tid >= len(self.id_to_tok):
                continue
            if self.byte_offset <= tid < self.byte_offset + 256:
                byte_buf.append(tid - self.byte_offset)
                continue
            _flush_bytes()
            if tid in (self.pad_id, self.bos_id, self.eos_id) and skip_special:
                continue
            tok = self.id_to_tok[tid]
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            out.append(tok)

        _flush_bytes()
        return "".join(out)

    def save(self, path: Path | str) -> dict[str, Any]:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "2.0",
            "vocab_size": self.vocab_size,
            "vocab_hash": self.vocab_hash,
            "extra_tokens": [
                t for t in self.id_to_tok
                if t not in SPECIAL_TOKENS
                and not (t.startswith("<0x") and t.endswith(">") and len(t) == 6)
                and t not in ATOMIC_SYMBOLS
            ],
        }
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {
            "path": str(dest),
            "bytes": dest.stat().st_size,
            "vocab_size": self.vocab_size,
            "vocab_hash": self.vocab_hash,
        }

    @classmethod
    def load(cls, path: Path | str) -> "UniversalSymbolicTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(extra_tokens=data.get("extra_tokens") or None)
        if data.get("vocab_hash") and tok.vocab_hash != data["vocab_hash"]:
            raise ValueError(
                f"Tokenizer hash mismatch: file={data['vocab_hash']} loaded={tok.vocab_hash}"
            )
        return tok


def verify_roundtrip(tok: UniversalSymbolicTokenizer | None = None) -> dict[str, Any]:
    """Verify 100% lossless round-trip across math, physics, chem, astro, code & Unicode."""
    tok = tok or UniversalSymbolicTokenizer()
    samples = [
        "<Q> [algebra] factor x**2 - 5*x + 6 <STEP> lhs=x**2 - 5*x + 6 ; rhs=(x - 2)*(x - 3) <CHECK> <OK> <ANS> (x - 2)*(x - 3)",
        "diff(x**3 * sin(2*x), x) = 3*x**2*sin(2*x) + 2*x**3*cos(2*x)",
        "integrate(x*exp(x), x) = (x - 1)*exp(x)",
        "F = m * a; E = 0.5*m*v**2; v_esc = sqrt(2*G*M/R)",
        "2*H2 + O2 -> 2*H2O; P*V = n*R*T; ΔG = ΔH - T*ΔS",
        "New element candidate: Z=120, N=184, symbol=Ubn, E_bind=7.1 MeV/nucleon",
        "int main() { return (a <= b) && (c != 0) ? 1 : 0; }",
        "Hinglish test: x का मान 5 है 🚀",
    ]
    failed = []
    for s in samples:
        dec = tok.decode(tok.encode(s, add_bos=False, add_eos=False))
        if dec != s:
            failed.append({"input": s, "decoded": dec})
    return {
        "vocab_size": tok.vocab_size,
        "vocab_hash": tok.vocab_hash,
        "samples": len(samples),
        "exact_roundtrip": len(samples) - len(failed),
        "passed": len(failed) == 0,
        "failures": failed,
    }


if __name__ == "__main__":
    t = UniversalSymbolicTokenizer()
    print(json.dumps(verify_roundtrip(t), indent=2, ensure_ascii=False))
