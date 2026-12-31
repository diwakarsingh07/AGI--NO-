"""Bottleneck #4 Fix: Real Verified Skill Harvester (Books + SymPy + GCC + Safe GitHub OSS).

Replaces synthetic-only dummy functions with real grounded skills carrying explicit
provenance (`local_book`, `sympy_verified`, `gcc_verified`, `github_oss`) and strict
AST security + license gating.
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Optional

import sympy as sp

from v149.factory import audit_code
from .verifier import verify_c_compile_and_run, verify_sympy_identity


ALLOWED_OSS_LICENSES = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc"}


def harvest_local_books(
    raw_dir: Path | str = "D:/AGI_V1/raw_data",
    max_chunks_per_file: int = 80,
    min_chars: int = 120,
    max_chars: int = 600,
) -> list[dict[str, Any]]:
    """Harvest real verbatim study chunks from local curriculum/logic books."""
    root = Path(raw_dir)
    if not root.is_dir():
        return []
    skills: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
        kept = 0
        for p in paras:
            if len(p) < min_chars:
                continue
            chunk = p[:max_chars]
            # Infer coarse domain from filename
            fname = path.name.lower()
            if "math" in fname:
                domain = "math"
            elif "logic" in fname or "dowden" in fname:
                domain = "logic"
            elif "science" in fname or "physics" in fname:
                domain = "physics"
            else:
                domain = "general"
            skills.append({
                "domain": domain,
                "source": "local_book",
                "origin": path.name,
                "input": f"{domain} concept from {path.stem}: {chunk[:180]}",
                "output": chunk,
                "verified": True,
            })
            kept += 1
            if kept >= max_chunks_per_file:
                break
    return skills


def harvest_real_sympy_skills() -> list[dict[str, Any]]:
    """Harvest real calculus, trig, algebra, and algebraic-identity skills verified by SymPy."""
    x, y, a, b = sp.symbols("x y a b")
    identities = [
        ("algebra", "(x + y)**2", "x**2 + 2*x*y + y**2"),
        ("algebra", "(x - y)**2", "x**2 - 2*x*y + y**2"),
        ("algebra", "x**2 - y**2", "(x - y)*(x + y)"),
        ("algebra", "x**3 - y**3", "(x - y)*(x**2 + x*y + y**2)"),
        ("algebra", "x**3 + y**3", "(x + y)*(x**2 - x*y + y**2)"),
        ("algebra", "(a + b)*(a - b)", "a**2 - b**2"),
        ("trig", "sin(x)**2 + cos(x)**2", "1"),
        ("trig", "1 + tan(x)**2", "1/cos(x)**2"),
        ("trig", "sin(2*x)", "2*sin(x)*cos(x)"),
        ("trig", "cos(2*x)", "cos(x)**2 - sin(x)**2"),
        ("calculus", "diff(x**2, x)", "2*x"),
        ("calculus", "diff(x**3, x)", "3*x**2"),
        ("calculus", "diff(x**4, x)", "4*x**3"),
        ("calculus", "diff(sin(x), x)", "cos(x)"),
        ("calculus", "diff(cos(x), x)", "-sin(x)"),
        ("calculus", "diff(exp(x), x)", "exp(x)"),
        ("calculus", "diff(log(x), x)", "1/x"),
        ("calculus", "diff(tan(x), x)", "1/cos(x)**2"),
        ("calculus", "integrate(2*x, x)", "x**2"),
        ("calculus", "integrate(cos(x), x)", "sin(x)"),
        ("calculus", "integrate(exp(x), x)", "exp(x)"),
        ("calculus", "integrate(1/x, x)", "log(x)"),
    ]
    out: list[dict[str, Any]] = []
    for sub, lhs, rhs in identities:
        v = verify_sympy_identity(lhs, rhs)
        if v["ok"]:
            out.append({
                "domain": "math",
                "source": "sympy_verified",
                "origin": f"sympy:{sub}",
                "input": f"math {sub} verify {lhs}",
                "output": f"{lhs} = {rhs}",
                "verified": True,
            })
    return out


def harvest_real_c_skills() -> list[dict[str, Any]]:
    """Harvest real classic C algorithms compiled with `gcc -O2 -std=c11 -Wall -Werror`."""
    algos = [
        ("binary_search", '#include <stdio.h>\nstatic int bs(const int*a,int n,int t){int l=0,r=n-1;while(l<=r){int m=l+(r-l)/2;if(a[m]==t)return m;if(a[m]<t)l=m+1;else r=m-1;}return -1;}\nint main(void){int a[]={2,5,8,12,16,23};printf("%d",bs(a,6,16));return 0;}', "4"),
        ("euclid_gcd", '#include <stdio.h>\nstatic int gcd(int a,int b){while(b){int t=a%b;a=b;b=t;}return a;}\nint main(void){printf("%d",gcd(1071,462));return 0;}', "21"),
        ("fast_pow", '#include <stdio.h>\nstatic long long fpow(long long b,int e){long long r=1;while(e){if(e&1)r*=b;b*=b;e>>=1;}return r;}\nint main(void){printf("%lld",fpow(2,10));return 0;}', "1024"),
        ("is_prime", '#include <stdio.h>\nstatic int prime(int n){if(n<2)return 0;for(int i=2;i*i<=n;i++)if(n%i==0)return 0;return 1;}\nint main(void){printf("%d,%d",prime(29),prime(35));return 0;}', "1,0"),
        ("popcount", '#include <stdio.h>\nstatic int pc(unsigned x){int c=0;while(x){x&=x-1;c++;}return c;}\nint main(void){printf("%d",pc(255u));return 0;}', "8"),
        ("fib_iter", '#include <stdio.h>\nint main(void){int a=0,b=1;for(int i=0;i<12;i++){int t=a+b;a=b;b=t;}printf("%d",a);return 0;}', "144"),
    ]
    out: list[dict[str, Any]] = []
    for name, code, expected in algos:
        res = verify_c_compile_and_run(code, expected_stdout=expected)
        if res["ok"]:
            out.append({
                "domain": "c_systems",
                "source": "gcc_verified",
                "origin": f"c11:{name}",
                "input": f"c algorithm {name}",
                "output": f"gcc -Wall -Werror exit0 stdout={expected}",
                "verified": True,
            })
    return out


def fetch_github_skill_safe(
    owner_repo: str,
    file_path: str,
    branch: str = "master",
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Safely inspect & AST-audit a Python skill from a permissively licensed GitHub repo."""
    # 1. Verify license via GitHub API first
    meta_url = f"https://api.github.com/repos/{owner_repo}"
    req = urllib.request.Request(meta_url, headers={"User-Agent": "Sovereign-SkillHarvester/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            meta = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception as exc:
        return {"accepted": False, "reason": f"License check failed: {exc}"}

    lic = ((meta.get("license") or {}).get("spdx_id") or "").lower()
    if lic not in ALLOWED_OSS_LICENSES:
        return {"accepted": False, "reason": f"Disallowed/unknown license: '{lic}'"}

    # 2. Download raw file & run AST safety audit
    raw_url = f"https://raw.githubusercontent.com/{owner_repo}/{branch}/{file_path}"
    raw_req = urllib.request.Request(raw_url, headers={"User-Agent": "Sovereign-SkillHarvester/1.0"})
    try:
        with urllib.request.urlopen(raw_req, timeout=timeout) as resp:
            source = resp.read().decode("utf-8", errors="ignore")
    except Exception as exc:
        return {"accepted": False, "reason": f"Download failed: {exc}"}

    audit = audit_code(source)
    return {
        "accepted": audit.safe,
        "license": lic,
        "repo": owner_repo,
        "file_path": file_path,
        "bytes": len(source.encode("utf-8")),
        "audit_reason": audit.reason,
        "source": source if audit.safe else None,
    }


def harvest_all_real_skills(
    raw_dir: Path | str = "D:/AGI_V1/raw_data",
    out_path: Path | str = "sovereign/artifacts/real_skills.jsonl",
) -> dict[str, Any]:
    books = harvest_local_books(raw_dir=raw_dir)
    sympy_s = harvest_real_sympy_skills()
    c_s = harvest_real_c_skills()
    all_skills = books + sympy_s + c_s

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in all_skills) + ("\n" if all_skills else ""),
        encoding="utf-8",
    )
    by_domain: dict[str, int] = {}
    for s in all_skills:
        by_domain[s["domain"]] = by_domain.get(s["domain"], 0) + 1
    return {
        "total_skills": len(all_skills),
        "local_books": len(books),
        "sympy_verified": len(sympy_s),
        "gcc_verified": len(c_s),
        "by_domain": by_domain,
        "output_path": str(dest),
    }


if __name__ == "__main__":
    print(json.dumps(harvest_all_real_skills(), indent=2))
