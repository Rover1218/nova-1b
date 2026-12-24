from __future__ import annotations

import pytest

from llmdata.distill.assemble import assemble
from llmdata.distill.sandbox import run_program


def lines(program: str) -> list[str]:
    return [line for line in program.splitlines() if line.strip()]


def test_the_program_is_the_solution_followed_by_the_tests():
    program = assemble("python", "def add(a, b):\n    return a + b", "assert add(2, 3) == 5")
    assert lines(program) == ["def add(a, b):", "    return a + b", "assert add(2, 3) == 5"]
    assert run_program("python", program).status == "pass"


def test_without_the_solution_the_tests_run_alone():
    assert run_program("python", assemble("python", "", "assert add(2, 3) == 5")).status == "fail"


@pytest.mark.parametrize(("language", "line"), [
    ("python", "from stratified_block_cv import stratified_block_cv"),
    ("python", "import solution"),
    ("javascript", "const { add } = require('./add');"),
    ("javascript", "import { add } from './add.js';"),
    ("typescript", "import { add } from \"../src/add\";"),
    ("c", "#include \"add.h\""),
    ("cpp", "#include \"LogParser.h\""),
    ("php", "require_once 'add.php';"),
    ("php", "include __DIR__ . '/add.php';"),
    ("ruby", "require_relative 'add'"),
    ("ruby", "require './add'"),
    ("rust", "mod add;"),
    ("rust", "use crate::add::add;"),
    ("shell", "source ./add.sh"),
    ("shell", ". ./add.sh"),
    ("swift", "@testable import Calculator"),
    ("java", "package com.example;"),
])
def test_lines_that_load_the_solution_from_another_file_are_dropped(language, line):
    assert line not in assemble(language, "code", f"{line}\nrest")


@pytest.mark.parametrize(("language", "line"), [
    ("python", "import math"),
    ("python", "from collections import Counter"),
    ("c", "#include <assert.h>"),
    ("javascript", "const assert = require('assert');"),
    ("ruby", "require 'set'"),
])
def test_standard_library_imports_stay(language, line):
    assert line in assemble(language, "code", f"{line}\nrest")


def test_java_imports_go_first_and_only_main_stays_public():
    program = assemble("java", "import java.util.List;\n\npublic class Stats {\n    static int one() { return 1; }\n}",
                       "import java.util.List;\nimport java.util.Map;\n\npublic class Main {\n"
                       "    public static void main(String[] args) {}\n}")
    assert lines(program)[:2] == ["import java.util.List;", "import java.util.Map;"]
    assert "class Stats {" in program and "public class Stats" not in program and "public class Main {" in program


def test_csharp_using_directives_go_first():
    program = assemble("csharp", "using System.Linq;\n\npublic static class Calc\n{\n}",
                       "using System;\nusing System.Linq;\n\nclass Program\n{\n    static void Main()\n    {\n"
                       "        using var reader = new System.IO.StringReader(\"\");\n    }\n}")
    assert lines(program)[:2] == ["using System.Linq;", "using System;"]
    assert "        using var reader = new System.IO.StringReader(\"\");" in program


def test_swift_imports_go_first():
    program = assemble("swift", "func add(_ a: Int, _ b: Int) -> Int { return a + b }", "import Foundation\n\nprint(add(1, 2))")
    assert lines(program)[0] == "import Foundation"


def test_go_gets_one_package_line_and_one_merged_import_block():
    code = "package main\n\nimport \"fmt\"\n\nfunc add(a, b int) int { return a + b }"
    tests = "package main\n\nimport (\n\t\"fmt\"\n\t\"os\"\n)\n\nfunc main() {\n\tfmt.Println(add(1, 2))\n\tos.Exit(0)\n}"
    program = assemble("go", code, tests)
    assert lines(program)[:5] == ["package main", "import (", "\t\"fmt\"", "\t\"os\"", ")"]
    assert program.count("package main") == 1 and program.count("import") == 1


def test_php_has_one_opening_tag_and_the_solution_cannot_close_it():
    program = assemble("php", "<?php\nfunction add($a, $b) { return $a + $b; }\n?>", "<?php\nassert(add(2, 3) === 5);")
    assert program.startswith("<?php") and program.count("<?php") == 1 and "?>" not in program
    assert assemble("php", "function f() {}", "f();").startswith("<?php")


def test_sql_tests_read_the_query_from_a_variable():
    program = assemble("sql", "SELECT a + b FROM t", "import sqlite3\nprint(SOLUTION_SQL)")
    assert lines(program)[0] == "SOLUTION_SQL = 'SELECT a + b FROM t'"
    assert run_program("sql", program.replace("print", "assert SOLUTION_SQL.startswith('SELECT') or print")).status == "pass"


@pytest.mark.parametrize("own", ["SOLUTION_SQL = 'SELECT 2'", 'SOLUTION_SQL = """\nSELECT 2\n"""',
                                 "SOLUTION_SQL = (\n    'SELECT '\n    '2'\n)"])
def test_sql_tests_cannot_replace_the_query_they_are_given(own):
    program = assemble("sql", "SELECT 1", f"import sqlite3\n\n{own}\nassert sqlite3.connect(':memory:')"
                                          ".execute(SOLUTION_SQL).fetchone()[0] == 1")
    assert program.count("SOLUTION_SQL =") == 1 and "SELECT 2" not in program
    assert run_program("sql", program).status == "pass"
