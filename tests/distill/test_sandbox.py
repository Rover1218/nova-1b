from __future__ import annotations

import os
import shutil

import pytest

from llmdata.config import CODE_TARGETS
from llmdata.distill.sandbox import (OUTPUT_LIMIT, RUNTIMES, SELF_TESTS, RunResult, Runtime, run_program,
                                     sandbox_self_test)


def test_every_runnable_language_has_a_runtime_and_a_self_test():
    runnable = set(CODE_TARGETS) - {"markdown"}
    assert set(RUNTIMES) == runnable and set(SELF_TESTS) == runnable
    assert all(" + " in solution for solution, _ in SELF_TESTS.values())  # the broken solution swaps it for " - "


def test_a_passing_program_passes():
    assert run_program("python", "assert 1 + 1 == 2\n").status == "pass"


def test_a_failing_program_fails_and_keeps_its_output():
    result = run_program("python", "print('checking')\nassert 1 + 1 == 3\n")
    assert result.status == "fail" and "checking" in result.output and "AssertionError" in result.output


def test_a_slow_program_times_out():
    slow = {"python": Runtime("main.py", RUNTIMES["python"].run, run_timeout=1.0)}
    assert run_program("python", "while True:\n    pass\n", runtimes=slow).status == "timeout"


def test_endless_output_is_cut_to_its_tail():
    result = run_program("python", "import sys\nfor i in range(200_000):\n    print('line', i)\n")
    assert result.status == "pass" and len(result.output) <= OUTPUT_LIMIT and "line 199999" in result.output


def test_a_missing_toolchain_is_reported_not_raised():
    missing = {"cobol": Runtime("main.cob", ("no-such-compiler-xyz", "main.cob"))}
    assert run_program("cobol", "", runtimes=missing).status == "missing_toolchain"


def test_a_compile_error_is_its_own_outcome():
    broken = {"python": Runtime("main.py", RUNTIMES["python"].run, compile=(RUNTIMES["python"].run[0], "-c",
                                                                                "raise SystemExit(1)"))}
    assert run_program("python", "", runtimes=broken).status == "compile_error"


def test_unknown_languages_are_rejected():
    with pytest.raises(ValueError, match="no runtime"):
        run_program("cobol", "")


def test_self_test_reports_ok_when_good_passes_and_bad_fails():
    assert sandbox_self_test(["python", "sql"]) == {"python": "ok", "sql": "ok"}


def test_self_test_explains_a_broken_toolchain():
    result = sandbox_self_test(["python"], run=lambda language, program: RunResult("missing_toolchain", "no python"))
    assert result["python"].startswith("good program: missing_toolchain, broken program: missing_toolchain, "
                                       "tests alone: missing_toolchain")


def test_self_test_fails_when_the_tests_pass_without_the_solution():
    result = sandbox_self_test(["python"], run=lambda language, program: RunResult(
        "fail" if "a - b" in program else "pass"))
    assert result["python"].startswith("good program: pass, broken program: fail, tests alone: pass")


@pytest.mark.parametrize("language", sorted(set(RUNTIMES) - {"python", "sql"}))
def test_other_languages_when_their_toolchain_is_installed(language):
    tool = (RUNTIMES[language].compile or RUNTIMES[language].run)[0]
    if os.name != "posix" or shutil.which(tool) is None:
        pytest.skip(f"{tool} not installed here; checked by the Kaggle sandbox self-test")
    assert sandbox_self_test([language]) == {language: "ok"}


def test_java_and_php_run_with_assertions_enabled():
    assert "-ea" in RUNTIMES["java"].run
    assert "zend.assertions=1" in RUNTIMES["php"].run and "assert.exception=1" in RUNTIMES["php"].run


def test_interpreted_languages_get_a_syntax_check_and_go_builds_first():
    assert RUNTIMES["python"].compile[1:] == ("-m", "py_compile", "main.py")
    for language, flag in (("javascript", "--check"), ("php", "-l"), ("ruby", "-c"), ("shell", "-n")):
        assert flag in RUNTIMES[language].compile
    assert RUNTIMES["go"].compile[:2] == ("go", "build") and RUNTIMES["go"].run == ("./prog",)
    assert RUNTIMES["csharp"].build_error and RUNTIMES["typescript"].build_error


def test_a_python_syntax_error_is_a_compile_error():
    assert run_program("python", "def broken(:\n    pass\n").status == "compile_error"


def test_a_failure_message_with_exit_status_0_is_a_failure():
    assert run_program("python", "print('Assertion failed: add')\n").status == "fail"
    assert run_program("python", "print('Test failed: add(2, 3)')\n").status == "fail"


def test_build_errors_reported_by_the_run_step_are_compile_errors():
    runtime = {"python": Runtime("main.py", RUNTIMES["python"].run, build_error=r"error CS\d{4}")}
    program = "import sys\nprint('main.cs(3,1): error CS8803: top-level statements')\nsys.exit(1)\n"
    assert run_program("python", program, runtimes=runtime).status == "compile_error"


def test_self_tests_fail_through_each_languages_own_assertion():
    tests = {language: pair[1] for language, pair in SELF_TESTS.items()}
    assert "assert Objects.equals(Calculator.add(2, 3), 5)" in tests["java"]
    assert "console.assert" in tests["javascript"] and "console.assert" in tests["typescript"]
    assert "assert(add(2, 3) === 5)" in tests["php"]
    assert "class Program" in tests["csharp"] and "static void Main" in tests["csharp"]


def test_self_tests_exercise_the_assembly_rules_on_kaggle():
    # Tests that load the solution from another file, and imports that must move to the top of the file.
    tests = {language: pair[1] for language, pair in SELF_TESTS.items()}
    for language, line in (("python", "from solution import add"), ("c", '#include "add.h"'),
                           ("cpp", '#include "add.hpp"'), ("javascript", "require('./add')"),
                           ("typescript", "from './add'"), ("php", "require_once"), ("ruby", "require_relative"),
                           ("rust", "use crate::"), ("shell", "source ./add.sh")):
        assert line in tests[language], language
    assert "import java.util.Objects;" in tests["java"] and "public class" in SELF_TESTS["java"][0]
    assert tests["csharp"].startswith("using System;") and tests["swift"].startswith("import Foundation")
    assert '"fmt"' in SELF_TESTS["go"][0] and '"fmt"' in tests["go"] and "package main" in tests["go"]


def test_secrets_are_not_passed_to_generated_programs(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-value-123")
    monkeypatch.setenv("KAGGLE_KEY", "secret-value-456")
    result = run_program("python", "import os\nprint(os.environ.get('HF_TOKEN'), os.environ.get('KAGGLE_KEY'))\n")
    assert result.status == "pass" and "secret-value" not in result.output


def test_a_program_cannot_delete_its_own_output():
    program = ("import os\nprint('kept', flush=True)\n"
               "for name in os.listdir('.'):\n    if os.path.isfile(name):\n        os.remove(name)\n")
    result = run_program("python", program)
    assert result.status == "pass" and "kept" in result.output
