"""Build the program to run from a solution and a separate block of tests.

The teacher writes tests the way programmers do: as their own file that loads the solution. We put the solution
first and the tests after it in one file, drop the tests' lines that load the solution from another file, and
move imports to the top where the language requires it.
"""
from __future__ import annotations

import ast
import functools
import importlib.util
import re
from collections.abc import Callable

_RELATIVE = r"""['"]\.{1,2}/"""
# Lines (in the tests) that load the solution from another file, per language.
_LOCAL_LOAD = {
    "javascript": re.compile(rf"require\(\s*{_RELATIVE}|^\s*import\b.*\bfrom\s*{_RELATIVE}|^\s*import\s*{_RELATIVE}"),
    "c": re.compile(r'^\s*#\s*include\s*"'),
    "php": re.compile(r"^\s*(?:require|include)(?:_once)?\b"),
    "ruby": re.compile(rf"^\s*require_relative\b|^\s*(?:require|load)\s*\(?\s*{_RELATIVE}"),
    "rust": re.compile(r"^\s*(?:pub\s+)?mod\s+\w+\s*;|^\s*use\s+(?:crate|super|self)::"),
    "shell": re.compile(r"^\s*(?:source|\.)\s+\S+"),
    "swift": re.compile(r"^\s*@testable\s+import\b"),
    "java": re.compile(r"^\s*package\s+[\w.]+\s*;"),
}
_LOCAL_LOAD["typescript"] = _LOCAL_LOAD["javascript"]
_LOCAL_LOAD["cpp"] = _LOCAL_LOAD["c"]
# Top-level lines that must come before any declaration, per language.
_HOISTED = {
    "java": re.compile(r"^import\s+(?:static\s+)?[\w.]+(?:\.\*)?\s*;\s*$"),
    "csharp": re.compile(r"^(?:global\s+)?using\s+(?:static\s+)?(?:\w+\s*=\s*)?[\w.<>, ]+\s*;\s*$"),
    "swift": re.compile(r"^import\s+[\w.]+\s*$"),
}
_PY_IMPORT = re.compile(r"^(\s*)(?:from\s+(\.*[\w.]*)\s+import\s+.+|import\s+([\w.]+(?:\s+as\s+\w+)?"
                        r"(?:\s*,\s*[\w.]+(?:\s+as\s+\w+)?)*))\s*$")
_JAVA_PUBLIC_TYPE = re.compile(r"^public\s+((?:(?:abstract|final|sealed|non-sealed|static|strictfp)\s+)*"
                               r"(?:class|interface|enum|record|@interface)\s+(\w+))")
_GO_PACKAGE = re.compile(r"^\s*package\s+\w+\s*$")
_GO_IMPORT = re.compile(r'^import\s+((?:[\w.]+\s+)?"[^"]+")\s*$')


@functools.lru_cache(maxsize=1024)
def _python_module_exists(name: str) -> bool:
    top = name.split(".")[0]
    if not top:
        return False  # a relative import: always the solution's own package
    try:
        return importlib.util.find_spec(top) is not None
    except (ImportError, ValueError):
        return False


def _drop_python_loads(tests: str) -> str:
    """Drop imports of modules that do not exist here (the solution's file); keep indented blocks valid."""
    kept = []
    for line in tests.splitlines():
        match = _PY_IMPORT.match(line)
        if match:
            modules = [match.group(2)] if match.group(2) is not None else \
                [part.split()[0] for part in match.group(3).split(",")]
            if not any(_python_module_exists(module) for module in modules):
                if match.group(1):
                    kept.append(f"{match.group(1)}pass")
                continue
        kept.append(line)
    return "\n".join(kept)


def _drop_js_loads(tests: str) -> str:
    """Drop relative imports, including ``import {\\n a,\\n b\\n} from './x';`` spread over several lines."""
    kept: list[str] = []
    pending: list[str] = []
    for line in tests.splitlines():
        if pending or re.match(r"^\s*import\s*\{[^}]*$", line):
            pending.append(line)
            if re.search(r"\bfrom\s*['\"]", line):
                if not re.search(rf"\bfrom\s*{_RELATIVE}", line):
                    kept.extend(pending)
                pending = []
            continue
        if not _LOCAL_LOAD["javascript"].search(line):
            kept.append(line)
    return "\n".join([*kept, *pending])


def _drop_own_query(tests: str) -> str:
    """Drop the tests' own top-level ``SOLUTION_SQL = ...`` (one or more lines): the solution's query is used."""
    lines, kept, i = tests.splitlines(), [], 0
    while i < len(lines):
        if not re.match(r"SOLUTION_SQL\s*=", lines[i]):
            kept.append(lines[i])
            i += 1
            continue
        end = i + 1
        while end < len(lines) and not _parses("\n".join(lines[i:end])):
            end += 1
        i = end
    return "\n".join(kept)


def _parses(source: str) -> bool:
    try:
        ast.parse(source)
    except SyntaxError:
        return False
    return True


def drop_local_loads(language: str, tests: str) -> str:
    if language == "sql":
        return _drop_python_loads(_drop_own_query(tests))
    if language == "python":
        return _drop_python_loads(tests)
    if language in ("javascript", "typescript"):
        return _drop_js_loads(tests)
    pattern = _LOCAL_LOAD.get(language)
    if pattern is None:
        return tests
    return "\n".join(line for line in tests.splitlines() if not pattern.search(line))


def _split_hoisted(pattern: re.Pattern[str], source: str) -> tuple[list[str], str]:
    hoisted = [line.strip() for line in source.splitlines() if pattern.match(line)]
    return hoisted, "\n".join(line for line in source.splitlines() if not pattern.match(line))


def _join(header: list[str], *parts: str) -> str:
    unique = list(dict.fromkeys(header))
    blocks = ["\n".join(unique)] if unique else []
    blocks += [part.strip("\n") for part in parts if part.strip()]
    return "\n\n".join(blocks) + "\n"


def _go_parts(source: str) -> tuple[list[str], str]:
    imports, body, in_block = [], [], False
    for line in source.splitlines():
        stripped = line.strip()
        if in_block:
            if stripped == ")":
                in_block = False
            elif stripped and not stripped.startswith("//"):
                imports.append(stripped)
        elif stripped.startswith("import (") and not line[:1].isspace():
            in_block = True
        elif _GO_IMPORT.match(line):
            imports.append(_GO_IMPORT.match(line).group(1))
        elif not _GO_PACKAGE.match(line):
            body.append(line)
    return imports, "\n".join(body)


def _assemble_go(code: str, tests: str) -> str:
    code_imports, code_body = _go_parts(code)
    test_imports, test_body = _go_parts(tests)
    imports = list(dict.fromkeys([*code_imports, *test_imports]))
    header = ["package main"] + (["", "import (", *(f"\t{spec}" for spec in imports), ")"] if imports else [])
    return "\n".join(header) + "\n\n" + _join([], code_body, test_body)


def _php_body(source: str) -> str:
    text = re.sub(r"^\s*<\?php\b", "", source.strip(), count=1)
    return re.sub(r"\n?\?>\s*$", "", text)


def _assemble_php(code: str, tests: str) -> str:
    return "<?php\n" + _join([], _php_body(code), _php_body(tests))


def _assemble_java(code: str, tests: str) -> str:
    code_imports, code_body = _split_hoisted(_HOISTED["java"], code)
    test_imports, test_body = _split_hoisted(_HOISTED["java"], tests)

    def unpublic(match: re.Match[str]) -> str:  # Main.java may hold only one public type: Main
        return match.group(0) if match.group(2) == "Main" else match.group(1)

    bodies = ["\n".join(_JAVA_PUBLIC_TYPE.sub(unpublic, line) for line in body.splitlines())
              for body in (code_body, test_body)]
    return _join([*code_imports, *test_imports], *bodies)


def _assemble_hoisting(language: str) -> Callable[[str, str], str]:
    def assemble_with(code: str, tests: str) -> str:
        code_header, code_body = _split_hoisted(_HOISTED[language], code)
        test_header, test_body = _split_hoisted(_HOISTED[language], tests)
        return _join([*code_header, *test_header], code_body, test_body)

    return assemble_with


_SPECIAL = {
    "go": _assemble_go,
    "php": _assemble_php,
    "java": _assemble_java,
    "csharp": _assemble_hoisting("csharp"),
    "swift": _assemble_hoisting("swift"),
    "sql": lambda code, tests: _join([f"SOLUTION_SQL = {code.strip()!r}"], tests),
}


def assemble(language: str, code: str, tests: str) -> str:
    """One runnable program: the solution (``code``, possibly empty) followed by the tests."""
    tests = drop_local_loads(language, tests)
    if language == "java":
        code = drop_local_loads(language, code)
    special = _SPECIAL.get(language)
    return special(code, tests) if special else _join([], code, tests)
