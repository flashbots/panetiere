#!/usr/bin/env python3
# Constant-time checks of the compiled code.
# Written by Claude (Anthropic).
#
# Usage, from anywhere in the repository, on x86-64 or aarch64 Linux:
#   python3 scripts/ct_check.py
#
# Needs Valgrind and objdump. Written for the toolchain CI uses (Rust 1.100).
#
# The script builds the library's tests once, optimized as for a release
# (`cargo rustc --profile bench`), together with their LLVM IR, and checks that
# test executable:
#   1. Valgrind: the ignored tests in modules named `ct` run under Memcheck. They
#      mark secret inputs as undefined, so Memcheck reports every branch and
#      every memory address that depends on them. Each test must pass without a
#      report, except the controls (`control_*`), which must be reported.
#      Reports from dependencies that are known and not ours to fix are
#      suppressed by `scripts/ct_check.supp`, which says why.
#   2. Divisions: the functions in FUNCTIONS must not contain a division or a
#      square root, whose time depends on the operands on many CPUs, and may
#      only call each other or the functions in ALLOWED_CALLS.
#      On aarch64, the linker may move a load or store into a stub that branches
#      back (the workaround for Cortex-A53 erratum 843419, `e843419@...`); such a
#      stub is checked as part of the function.
#   3. Inlining: the functions in FUNCTIONS and NOINLINE must be
#      `#[inline(never)]` (LLVM's `noinline`). Otherwise the copy that runs may
#      be inlined into its caller and optimized differently from the one checked.
# The functions in FUNCTIONS must not be generic: they're found by their symbol,
# and a generic function has one per instantiation.

import json
import os
import re
import resource
import subprocess
import sys

# Functions that must be division-free and never inlined, by architecture.
FUNCTIONS = {
    "x86_64": [
        "panetiere::dgauss::count",
        "panetiere::dgauss::count_scalar",
        "panetiere::dgauss::count_avx2",
        "panetiere::dgauss::with_signs",
    ],
    "aarch64": [
        "panetiere::dgauss::count",
        "panetiere::dgauss::count_scalar",
        "panetiere::dgauss::with_signs",
    ],
}
# Functions they may call besides each other. Only functions that receive nothing
# secret belong here: the division check doesn't look inside them (Valgrind
# still checks them for branches and addresses). std_detect's run-time CPU
# feature check takes no arguments.
ALLOWED_CALLS = ["std_detect::detect::cache::detect_and_initialize"]

DENY = {
    "x86_64": re.compile(r"^(i?div[bwlq]?|v?(div|sqrt)[sp][sd]|f(i?div|sqrt)\w*)$"),
    "aarch64": re.compile(r"^([us]div|fdiv|fsqrt)$"),
}
# Methods that the Valgrind tests check, which aren't division-free, so they
# only have to be never inlined.
NOINLINE = [
    "panetiere::iblt::Iblt::encode_with_r",
    "panetiere::ng::Ng::encode_with_key_into",
]
# The compiler's division routines for integers wider than a register.
DENY_CALLS = re.compile(r"__(u?(div|mod)|udivmod|divmod)[dt]i[34]")
# Symbol prefix of the linker's stubs for Cortex-A53 erratum 843419.
ERRATUM_STUB = "e843419@"
# Valgrind's exit code when it reports errors, distinct from a failing test (101).
# It takes precedence over the test's own exit code, so a test that is reported
# and also fails counts as reported; its output, printed with the failure, shows
# both.
VALGRIND_ERROR = 99


def mangled(path):
    """A regex for the symbol of the function `path` (crate::module::...::name) in
    Rust's v0 mangling, with any crate hash."""
    parts = path.split("::")
    idents = "".join(f"{len(p)}{p}" for p in parts[1:])
    return re.compile(
        rf"_RNv(?:Nt){{{len(parts) - 2}}}Cs[0-9A-Za-z]*_{len(parts[0])}{parts[0]}{idents}$"
    )


def mangled_method(path):
    """A regex for the symbol of the inherent method `path`
    (crate::module::...::Type::name) in Rust's v0 mangling, with any crate hash
    and impl disambiguator."""
    parts = path.split("::")
    crate, modules, ty, name = parts[0], parts[1:-2], parts[-2], parts[-1]
    idents = "".join(f"{len(m)}{m}" for m in modules)
    return re.compile(
        rf"_RNvM(?:s[0-9A-Za-z]*_)?(?:Nt){{{len(modules)}}}Cs[0-9A-Za-z]*_"
        rf"{len(crate)}{crate}{idents}NtB[0-9A-Za-z]*_{len(ty)}{ty}{len(name)}{name}$"
    )


def find_methods(funcs):
    """The symbols of the methods in NOINLINE among the disassembled `funcs`;
    returns them and the failures."""
    found, failures = {}, []
    for path in NOINLINE:
        pattern = mangled_method(path)
        names = [n for n in funcs if pattern.match(n)]
        found[path] = names[0] if len(names) == 1 else None
        if not names:
            failures.append(f"{path}: not found in the executable (inlined?)")
        elif len(names) > 1:
            failures.append(
                f"{path}: found {len(names)} times in the executable: {', '.join(names)}"
            )
    return found, failures


def build(root):
    # The keccak crate picks its AArch64 SHA3 backend at run time, by the CPU,
    # and Valgrind doesn't implement those instructions: the portable backend
    # for every architecture, so the build is the same on all.
    env = dict(os.environ, RUSTFLAGS='--cfg keccak_backend="soft"')
    out = subprocess.run(
        [
            "cargo",
            "rustc",
            "--quiet",
            "-p",
            "panetiere",
            "--lib",
            "--profile",
            "bench",
            "--target-dir",
            os.path.join(root, "target", "ct-check"),
            "--message-format=json-render-diagnostics",
            "--",
            "--emit=llvm-ir,link",
        ],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    for line in out.splitlines():
        msg = json.loads(line)
        if (
            msg.get("reason") == "compiler-artifact"
            and msg["target"]["name"] == "panetiere"
            and msg["profile"]["test"]
            and msg.get("executable")
        ):
            return msg["executable"]
    sys.exit("cargo built no test executable for panetiere")


def check_valgrind(exe, root):
    """Runs the tests in `ct` modules under Valgrind; returns the failures."""
    names = [
        line.removesuffix(": test")
        for line in subprocess.check_output(
            [exe, "--list", "--ignored", "--format", "terse"], text=True
        ).splitlines()
        if "::ct::" in line
    ]
    if not names:
        return ["no tests in `ct` modules found"]
    if not any(n.split("::")[-1].startswith("control_") for n in names):
        return ["no controls found"]
    # Valgrind can't run with the huge limit on open files some systems set.
    limit = lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (4096, 4096))
    failures = []
    for name in names:
        control = name.split("::")[-1].startswith("control_")
        run = subprocess.run(
            [
                "valgrind",
                "-q",
                f"--error-exitcode={VALGRIND_ERROR}",
                f"--suppressions={os.path.join(root, 'scripts', 'ct_check.supp')}",
                exe,
                "--ignored",
                "--exact",
                name,
                "--test-threads=1",
            ],
            capture_output=True,
            text=True,
            preexec_fn=limit,
            check=False,
        )
        reported = run.returncode == VALGRIND_ERROR
        ok = reported if control else run.returncode == 0
        want = "reported" if control else "clean"
        got = (
            "reported"
            if reported
            else "clean"
            if run.returncode == 0
            else f"exit code {run.returncode}"
        )
        print(f"  {name}: {got}{'' if ok else f' (should be {want})'}")
        if not ok:
            failures.append(
                f"{name}: {got}, should be {want}\n{run.stdout}{run.stderr}"
            )
    return failures


def disassembly(exe):
    """name -> list of (mnemonic, operands) for every function in exe, and the
    targets of its GOT slots (address -> address)."""
    funcs, current = {}, None
    for line in subprocess.check_output(
        ["objdump", "-d", "--no-show-raw-insn", exe], text=True
    ).splitlines():
        m = re.match(r"^([0-9a-f]+) <(.+)>:$", line)
        if m:
            current = funcs.setdefault(
                m.group(2), {"addr": int(m.group(1), 16), "body": []}
            )
            continue
        m = re.match(r"^\s+[0-9a-f]+:\s+(\S+)\s*(.*)$", line)
        if m and current is not None:
            current["body"].append((m.group(1), m.group(2)))
    got = {}
    for line in subprocess.check_output(
        ["readelf", "-rW", exe], text=True
    ).splitlines():
        f = line.split()
        if len(f) == 4 and f[2].endswith("_RELATIVE"):
            got[int(f[0], 16)] = int(f[3], 16)
    return funcs, got


def call_target(mnemonic, operands, current, by_addr, got):
    """The function a call or a jump out of the function `current` goes to: a name,
    None if it can't be resolved, or "" for an ordinary branch or a jump within
    `current`."""
    if not re.match(r"^(call|jmp|b|bl|blr|br)\b", mnemonic):
        return ""
    m = re.search(r"<([^>+]+)(\+0x[0-9a-f]+)?>", operands)
    if mnemonic.startswith(("call", "jmp")) and operands.startswith("*"):
        slot = re.search(r"#\s*([0-9a-f]+)", operands)
        target = got.get(int(slot.group(1), 16)) if slot else None
        return by_addr.get(target) if target is not None else None
    if mnemonic in ("blr", "br"):
        return None
    if m:
        return "" if m.group(1) == current else m.group(1)
    return ""


def check_stub(body, name, arch, by_addr, got):
    """Checks a linker stub that the function `name` branches to: it may only
    hold instructions that aren't denied and must end with a branch back into
    `name`. Returns the problems."""
    bad = []
    for i, (mnemonic, operands) in enumerate(body):
        if DENY[arch].match(mnemonic):
            bad.append(f"{mnemonic} {operands} (in a linker stub)")
        elif call_target(mnemonic, operands, name, by_addr, got) != "":
            bad.append(f"{mnemonic} {operands} (a branch out of a linker stub)")
        elif re.match(r"^(b|br|ret)\b", mnemonic) and i != len(body) - 1:
            bad.append(
                f"{mnemonic} {operands} (a linker stub that continues after a branch)"
            )
    if not body or body[-1][0] != "b":
        bad.append(
            "a linker stub that doesn't end with a branch back into the function"
        )
    return bad


def check_functions(funcs, got, arch):
    """Checks the listed functions among the disassembled `funcs` for divisions,
    calls and noinline; returns the failures."""
    by_addr = {f["addr"]: name for name, f in funcs.items()}
    listed = {path: mangled(path) for path in FUNCTIONS[arch]}
    allowed = [mangled(p) for p in ALLOWED_CALLS]
    found, failures = {}, []
    for path, pattern in listed.items():
        names = [n for n in funcs if pattern.match(n)]
        found[path] = names[0] if len(names) == 1 else None
        if not names:
            failures.append(f"{path}: not found in the executable (inlined?)")
        elif len(names) > 1:
            failures.append(
                f"{path}: found {len(names)} times in the executable: {', '.join(names)}"
            )
    symbols = {n for n in found.values() if n}
    for path, name in found.items():
        if name is None:
            continue
        bad = []
        for mnemonic, operands in funcs[name]["body"]:
            if DENY[arch].match(mnemonic):
                bad.append(f"{mnemonic} {operands}")
                continue
            target = call_target(mnemonic, operands, name, by_addr, got)
            if target == "":
                continue
            if (
                target is not None
                and target.startswith(ERRATUM_STUB)
                and target in funcs
            ):
                bad += check_stub(funcs[target]["body"], name, arch, by_addr, got)
                continue
            if target is None:
                bad.append(f"{mnemonic} {operands} (target unknown)")
            elif DENY_CALLS.search(target):
                bad.append(f"{mnemonic} {operands} (a division routine: {target})")
            elif target not in symbols and not any(a.match(target) for a in allowed):
                bad.append(
                    f"{mnemonic} {operands} (a function outside the list: {target})"
                )
        print(
            f"  {path}: {len(funcs[name]['body'])} instructions, {'ok' if not bad else 'NOT OK'}"
        )
        for b in bad:
            print(f"      {b}")
            failures.append(f"{path}: {b}")
    return failures, found


def check_noinline(exe, found):
    """Checks that the listed functions are noinline in the LLVM IR; returns the
    failures."""
    with open(exe + ".ll") as f:
        ir = f.read()
    groups = dict(re.findall(r"^attributes (#\d+) = \{ (.*) \}$", ir, re.MULTILINE))
    failures = []
    for path, name in found.items():
        if name is None:
            continue
        m = re.search(
            rf"^define [^\n]*@{re.escape(name)}\([^\n]*\)([^\n]*)\{{$", ir, re.MULTILINE
        )
        attrs = m and " ".join(
            groups.get(g, "") for g in re.findall(r"#\d+", m.group(1))
        )
        ok = bool(attrs) and re.search(r"\bnoinline\b", attrs) is not None
        print(f"  {path}: {'noinline' if ok else 'NOT noinline'}")
        if not ok:
            failures.append(f"{path}: not noinline (#[inline(never)])")
    return failures


def main():
    arch = os.uname().machine
    if arch not in FUNCTIONS:
        sys.exit(f"no rules for {arch}")
    root = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True
    ).strip()
    print(
        subprocess.check_output(["rustc", "--version"], cwd=root, text=True).strip(),
        arch,
    )
    exe = build(root)
    print("Valgrind:")
    failures = check_valgrind(exe, root)
    print("Divisions and calls:")
    funcs, got = disassembly(exe)
    more, found = check_functions(funcs, got, arch)
    failures += more
    print("Inlining:")
    failures += check_noinline(exe, found)
    methods, more = find_methods(funcs)
    failures += more
    failures += check_noinline(exe, methods)
    if failures:
        print(f"\n{len(failures)} failure(s):")
        for f in failures:
            print("  " + f)
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
