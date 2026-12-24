"""Compile and run one generated test program per language, each in its own temporary directory."""
from __future__ import annotations

import functools
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from llmdata.distill.assemble import assemble

OUTPUT_LIMIT = 4_000  # characters of program output kept for the report
FILE_LIMIT_BYTES = 64 * 2**20
SANDBOX_USER = "sandbox"  # created by llmdata.distill.kaggle.TOOLCHAINS
# Exit status 0 is not enough: console.assert and caught assertions only print.
FAILURE_OUTPUT = re.compile(r"Assertion failed|AssertionError|Traceback \(most recent call last\)|panicked at|"
                            r"\bFAILED\b|\b[Tt]ests? failed")
_SECRET_PREFIXES = ("KAGGLE", "HF_", "HUGGING")


@dataclass(frozen=True)
class Runtime:
    filename: str
    run: tuple[str, ...]
    compile: tuple[str, ...] = ()
    run_timeout: float = 10.0
    memory_mb: int | None = None  # address-space limit for the run step (native programs only)
    build_error: str | None = None  # regex: a failed run step whose output matches it is a compile error


@dataclass(frozen=True)
class RunResult:
    status: str  # "pass" | "fail" | "compile_error" | "timeout" | "missing_toolchain"
    output: str = ""


_NATIVE = ("./prog",)
_PY = sys.executable
RUNTIMES = MappingProxyType({
    "python": Runtime("main.py", (_PY, "main.py"), (_PY, "-m", "py_compile", "main.py")),
    "sql": Runtime("main.py", (_PY, "main.py"), (_PY, "-m", "py_compile", "main.py")),
    "c": Runtime("main.c", _NATIVE, ("gcc", "-std=c17", "-O1", "main.c", "-o", "prog", "-lm"), memory_mb=1024),
    "cpp": Runtime("main.cpp", _NATIVE, ("g++", "-std=c++17", "-O1", "main.cpp", "-o", "prog"), memory_mb=1024),
    "java": Runtime("Main.java", ("java", "-ea", "-cp", ".", "Main"), ("javac", "Main.java")),
    "javascript": Runtime("main.js", ("node", "main.js"), ("node", "--check", "main.js")),
    "typescript": Runtime("main.ts", ("tsx", "main.ts"), run_timeout=30.0, build_error=r"SyntaxError|Transform failed"),
    "csharp": Runtime("main.cs", ("dotnet", "run", "main.cs"), run_timeout=120.0, build_error=r"error CS\d{4}"),
    "php": Runtime("main.php", ("php", "-d", "zend.assertions=1", "-d", "assert.exception=1", "main.php"),
                   ("php", "-l", "main.php")),
    "go": Runtime("main.go", _NATIVE, ("go", "build", "-o", "prog", "main.go")),
    "rust": Runtime("main.rs", _NATIVE, ("rustc", "--edition", "2021", "-O", "main.rs", "-o", "prog"),
                    memory_mb=1024),
    "ruby": Runtime("main.rb", ("ruby", "main.rb"), ("ruby", "-c", "main.rb")),
    "swift": Runtime("main.swift", _NATIVE, ("swiftc", "main.swift", "-o", "prog")),
    "shell": Runtime("main.sh", ("bash", "main.sh"), ("bash", "-n", "main.sh")),
})

Runner = Callable[[str, str], RunResult]


@functools.lru_cache(maxsize=1)
def _sandbox_account() -> tuple[str, str] | None:
    """(user, home) to run generated code as when the checker runs as root on Linux; None otherwise."""
    if os.name != "posix" or os.geteuid() != 0:
        return None
    import pwd

    try:
        entry = pwd.getpwnam(SANDBOX_USER)
    except KeyError as exc:
        raise RuntimeError(f"running as root, but user {SANDBOX_USER!r} does not exist; the toolchain setup "
                           "creates it") from exc
    return entry.pw_name, entry.pw_dir


def _child_env(run_dir: str, home: str | None) -> dict[str, str]:
    """The checker's environment without secrets, with temporary files kept in the program's folder."""
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith(_SECRET_PREFIXES)}
    env.update(TMPDIR=run_dir, TMP=run_dir, TEMP=run_dir, DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1")
    if home is not None:
        env["HOME"] = home
    return env


def _limits(memory_mb: int | None) -> Callable[[], None]:
    def apply() -> None:  # runs in the child on POSIX only
        import resource

        resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT_BYTES, FILE_LIMIT_BYTES))
        if memory_mb is not None:
            limit = memory_mb * 2**20
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    return apply


def _execute(command: Sequence[str], cwd: str, timeout: float, memory_mb: int | None) -> tuple[int | None, str]:
    """(exit code, output tail), or (None, output tail) on timeout; FileNotFoundError for a missing toolchain.

    Output goes to an unnamed temporary file outside the program's folder, so a program can neither fill
    memory by printing endlessly (on Linux the file is also capped) nor delete it. As root on Linux the
    program runs as the unprivileged sandbox user.
    """
    posix = os.name == "posix"
    account = _sandbox_account()
    owner = {"user": account[0], "group": account[0], "extra_groups": []} if account else {}
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(list(command), cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, env=_child_env(cwd, account[1] if account else None),
                                start_new_session=posix, preexec_fn=_limits(memory_mb) if posix else None, **owner)
        try:
            code: int | None = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if posix:
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
            proc.wait()
            code = None
        log.seek(max(0, os.fstat(log.fileno()).st_size - OUTPUT_LIMIT * 4))
        return code, log.read().decode("utf-8", errors="replace")[-OUTPUT_LIMIT:]


def _classify(code: int | None, output: str, runtime: Runtime) -> RunResult:
    if code is None:
        return RunResult("timeout", output)
    if code != 0:
        compile_error = runtime.build_error is not None and re.search(runtime.build_error, output)
        return RunResult("compile_error" if compile_error else "fail", output)
    return RunResult("fail" if FAILURE_OUTPUT.search(output) else "pass", output)


def run_program(language: str, source: str, runtimes: Mapping[str, Runtime] = RUNTIMES,
                compile_timeout: float = 60.0) -> RunResult:
    """Write ``source`` to a fresh directory, compile or syntax-check it, run it, and classify the outcome."""
    runtime = runtimes.get(language)
    if runtime is None:
        raise ValueError(f"no runtime for language {language!r}")
    with tempfile.TemporaryDirectory(prefix="distill-", ignore_cleanup_errors=True) as tmp:
        if _sandbox_account() is not None:
            os.chmod(tmp, 0o777)  # the sandbox user writes compiler output here
        (Path(tmp) / runtime.filename).write_text(source, encoding="utf-8")
        try:
            if runtime.compile:
                code, output = _execute(runtime.compile, tmp, compile_timeout, None)
                if code is None:
                    return RunResult("timeout", output)
                if code != 0:
                    return RunResult("compile_error", output)
            code, output = _execute(runtime.run, tmp, runtime.run_timeout, runtime.memory_mb)
        except FileNotFoundError as exc:
            return RunResult("missing_toolchain", str(exc))
    return _classify(code, output, runtime)


# (solution, tests) per language, written the way the teacher writes them: the tests load the solution from
# another file (a line the assembler drops) and some need imports moved to the top of the file.
SELF_TESTS = MappingProxyType({
    "python": ("def add(a, b):\n    return a + b\n", "from solution import add\n\nassert add(2, 3) == 5\n"),
    "sql": ("SELECT a + b FROM t",
            "import sqlite3\n\ncon = sqlite3.connect(':memory:')\ncon.execute('CREATE TABLE t (a INTEGER, b INTEGER)')\n"
            "con.execute('INSERT INTO t VALUES (2, 3)')\nassert con.execute(SOLUTION_SQL).fetchone()[0] == 5\n"),
    "c": ("int add(int a, int b) { return a + b; }\n",
          '#include <assert.h>\n#include "add.h"\n\nint main(void) {\n    assert(add(2, 3) == 5);\n    return 0;\n}\n'),
    "cpp": ("int add(int a, int b) { return a + b; }\n",
            '#include <cassert>\n#include "add.hpp"\n\nint main() {\n    assert(add(2, 3) == 5);\n    return 0;\n}\n'),
    "java": ("public class Calculator {\n    static int add(int a, int b) { return a + b; }\n}\n",
             "import java.util.Objects;\n\nclass Main {\n    public static void main(String[] args) {\n"
             "        assert Objects.equals(Calculator.add(2, 3), 5);\n    }\n}\n"),
    "javascript": ("function add(a, b) { return a + b; }\n",
                   "const { add } = require('./add');\n\nconsole.assert(add(2, 3) === 5, 'add failed');\n"),
    "typescript": ("function add(a: number, b: number): number { return a + b; }\n",
                   "import { add } from './add';\n\nconsole.assert(add(2, 3) === 5, 'add failed');\n"),
    "csharp": ("public static class Calculator\n{\n    public static int Add(int a, int b) => a + b;\n}\n",
               "using System;\n\nclass Program\n{\n    static void Main()\n    {\n"
               "        if (Calculator.Add(2, 3) != 5) Environment.Exit(1);\n    }\n}\n"),
    "php": ("<?php\nfunction add($a, $b) { return $a + $b; }\n",
            "<?php\nrequire_once 'add.php';\n\nassert(add(2, 3) === 5);\n"),
    "go": ('package main\n\nimport "fmt"\n\nfunc add(a, b int) int { return a + b }\n\n'
           "func show(n int) string { return fmt.Sprint(n) }\n",
           'package main\n\nimport (\n\t"fmt"\n\t"os"\n)\n\nfunc main() {\n'
           '\tif add(2, 3) != 5 || show(5) != fmt.Sprint(5) {\n\t\tos.Exit(1)\n\t}\n}\n'),
    "rust": ("fn add(a: i32, b: i32) -> i32 { a + b }\n",
             "mod add;\nuse crate::add::add;\n\nfn main() {\n    assert_eq!(add(2, 3), 5);\n}\n"),
    "ruby": ("def add(a, b)\n  a + b\nend\n", "require_relative 'add'\n\nexit(1) unless add(2, 3) == 5\n"),
    "swift": ("func add(_ a: Int, _ b: Int) -> Int { return a + b }\n",
              "import Foundation\n\nif add(2, 3) != 5 { fatalError(\"add failed\") }\n"),
    "shell": ("add() { echo $(( $1 + $2 )); }\n", 'source ./add.sh\n\n[ "$(add 2 3)" -eq 5 ] || exit 1\n'),
})


def sandbox_self_test(languages: Sequence[str] | None = None, run: Runner = run_program) -> dict[str, str]:
    """Per language, "ok" if solution + tests pass, a broken solution + tests fail, and the tests alone do not
    pass; otherwise what went wrong. This also checks the assembly rules with each real toolchain."""
    results = {}
    for language in languages or sorted(SELF_TESTS):
        solution, tests = SELF_TESTS[language]
        good = run(language, assemble(language, solution, tests))
        bad = run(language, assemble(language, solution.replace(" + ", " - ", 1), tests))
        alone = run(language, assemble(language, "", tests))
        if good.status == "pass" and bad.status == "fail" and alone.status != "pass":
            results[language] = "ok"
        else:
            results[language] = (f"good program: {good.status}, broken program: {bad.status}, tests alone: "
                                 f"{alone.status}; {good.output.strip()[-300:]}")
    return results
