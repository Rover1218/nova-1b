"""The exact messages sent to the teacher for each kind of prompt."""
from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType

from llmdata.distill.assemble import drop_local_loads
from llmdata.distill.prompts import PromptSpec
from llmdata.distill.sandbox import SELF_TESTS
from llmdata.distill.topics import STYLES

Message = dict[str, str]
# Part of every run's identity (raw/meta.json): change it whenever the wording of any request changes, so
# shards written with different prompts are never mixed in one run.
# .2: tags as a list; .3: snippets capped (no lines > 300 chars, <= 6,000 chars); .4: a format example for Markdown
# and 89% code prompts (prompts.CODE_SHARE decides which index is a code prompt, so it belongs to the version too)
PROMPT_VERSION = "2026-10-15.4"

SYSTEM = ("You write high-quality training data for a programming and chat assistant. "
          "Follow the requested output format exactly and write nothing outside the requested tags.")
ANSWER_SYSTEM = ("You are a helpful, accurate assistant. Answer clearly and concisely. "
                 "Use Markdown and fenced code blocks where they help.")

NAMES = MappingProxyType({
    "python": "Python", "java": "Java", "cpp": "C++", "javascript": "JavaScript", "c": "C", "csharp": "C#",
    "typescript": "TypeScript", "php": "PHP", "go": "Go", "rust": "Rust", "ruby": "Ruby", "swift": "Swift",
    "sql": "SQL", "markdown": "Markdown", "shell": "Bash",
})
FENCES = MappingProxyType({"csharp": "csharp", "cpp": "cpp", "shell": "bash", "markdown": "markdown"})
TEST_CODE = MappingProxyType({
    "python": "Python 3 test code",
    "java": "Java test code: a `class Main` with `public static void main(String[] args)` that runs the tests "
            "(any `import` lines first; no `package` line)",
    "cpp": "C++17 test code with `int main()`",
    "javascript": "Node.js (CommonJS) test code",
    "c": "C17 test code with `int main(void)`",
    "csharp": "C# test code: a `class Program` whose `static void Main()` runs the tests (no top-level statements; "
              "any `using` lines first)",
    "typescript": "TypeScript test code (run with `tsx`)",
    "php": "PHP test code",
    "go": "Go test code with `func main()` in the same `package main`, listing the imports the tests need",
    "rust": "Rust test code with `fn main()` (compiled with `rustc --edition 2021`)",
    "ruby": "Ruby test code",
    "swift": "Swift test code as top-level statements (compiled with `swiftc`)",
    "shell": "Bash test code",
    "sql": "a Python 3 test script that uses the built-in `sqlite3` module: it creates the tables, inserts sample "
           "rows, runs the query from the variable `SOLUTION_SQL` (already defined, holding the SQL from the "
           "solution) and checks the result",
})
TEST_RULES = ("The tests are appended after {what} in the same file and run together as one program, so do not "
              "import, include or repeat {what}. Use only the standard library and no test framework (no pytest, "
              "unittest.main, JUnit, `#[test]` or Go's testing package). The tests must call {what} directly and "
              "must not catch test failures: the program must exit with status 0 only if every test passes, and "
              "with a non-zero status (for example a failed assertion) otherwise. Put only source code inside the "
              "tag, with no Markdown fences.")
NO_ENTRY_POINT = ("The code must not contain an entry point (no `main` function, no top-level statements in C# or "
                  "Swift); the tests add it.")
ONE_BLOCK = "The <solution> must contain exactly one code block."
ENVIRONMENT = ("The code and tests run on Linux using only the language's standard library: no third-party packages, "
               "crates or modules, and no Apple-only frameworks such as SwiftUI, UIKit or CoreGraphics.")
_LANGUAGE_NOTES = MappingProxyType({
    "shell": " In Bash the code defines functions only: no commands at the top level and no use of the script's "
             "arguments.",
})
_EXAMPLE_TASKS = MappingProxyType({
    "sql": "Write a query that returns a + b for each row of table t(a, b).",
    "shell": "Write a Bash function add that prints the sum of its two arguments.",
})
# Markdown is never run, so it has no sandbox self-test to build the example from. Without an example Qwen wrote
# "<task>...</solution>" with no <solution> opened in 23 of 25 Markdown answers (1,000-prompt run, 2026-10-14).
_MARKDOWN_EXAMPLE = ("<task>Write a short README section that explains how to install mytool with pip and how to "
                     "check which version is installed.</task>\n<solution>\n## Installation\n\n"
                     "Install the package with pip:\n\n```bash\npip install mytool\n```\n\n"
                     "Check that it worked:\n\n```bash\nmytool --version\n```\n</solution>")


def fence(language: str) -> str:
    return FENCES.get(language, language)


def _example(language: str, kind: str) -> str:
    """The exact reply format for ``kind``, shown in ``language`` with the sandbox self-test's add example (so
    the example we show is one that compiles and passes on Kaggle)."""
    solution, tests = (part.strip() for part in SELF_TESTS[language])
    tests = drop_local_loads(language, tests).strip()
    block = f"```{fence(language)}\n{solution}\n```"
    task = _EXAMPLE_TASKS.get(language, "Write a function add(a, b) that returns the sum of two numbers.")
    if kind == "fix-bug":
        buggy = solution.replace(" + ", " - ", 1)
        return (f"<task>My add code returns the wrong result:\n\n```{fence(language)}\n{buggy}\n```</task>\n"
                f"<buggy>\n{buggy}\n</buggy>\n<solution>\nIt subtracts instead of adding.\n\n{block}\n</solution>\n"
                f"<tests>\n{tests}\n</tests>")
    if kind == "write-tests":
        return (f"<task>Write tests for this code:\n\n{block}</task>\n<code>\n{solution}\n</code>\n"
                f"<tests>\n{tests}\n</tests>")
    return (f"<task>{task}</task>\n<solution>\nReturn the sum with the + operator.\n\n{block}\n</solution>\n"
            f"<tests>\n{tests}\n</tests>")


def _snippet_block(spec: PromptSpec) -> str:
    language = spec.source_language or spec.language
    return (f"Here is a real {NAMES[language]} code snippet, for inspiration only:\n\n"
            f"```{fence(language)}\n{spec.seed_text}\n```\n\n")


USER_VOICE = "written in the user's own words, as they would send it"
# Task descriptions the teacher sometimes pastes instead of writing a task (2,000-prompt trial: 29% of fix-bug and
# 52% of translate answers); the checker drops answers whose task starts like this.
COPIED_INSTRUCTION_STARTS = ("the user's request", "the user's question", "the user's message",
                             "the request as a user", "a message from a user", "a question from a user")


def _tags_intro(with_example: bool) -> str:
    see = "; see the example at the end" if with_example else ""
    return f"Reply with exactly these tags, in this order (each is described below{see}):\n"


def _tag(name: str, description: str) -> str:
    return f"- <{name}>: {description}\n"


def _tests_rule(language: str, what: str) -> str:
    return (_tag("tests", f"{TEST_CODE[language]}. {TEST_RULES.format(what=what)}") + ENVIRONMENT
            + _LANGUAGE_NOTES.get(language, ""))


def _format(language: str, kind: str) -> str:
    return (f"\n\nClose every tag you open. Example of the exact format (in {NAMES[language]}; write your own "
            f"task):\n\n{_example(language, kind)}")


def _implement(spec: PromptSpec) -> str:
    name, block = NAMES[spec.language], fence(spec.language)
    if spec.language == "markdown":
        return (_snippet_block(spec) + "Invent ONE new documentation-writing task inspired by it (for example a "
                "README section, API reference, guide or table); do not copy it. Then write the document.\n"
                + _tags_intro(True)
                + _tag("task", f"the user's request, {USER_VOICE}, with every detail needed")
                + _tag("solution", "the complete Markdown document")
                + "\n\nClose every tag you open. Example of the exact format (write your own task):\n\n"
                + _MARKDOWN_EXAMPLE)
    return (_snippet_block(spec) + f"Invent ONE new, self-contained {name} programming task inspired by it "
            "(do not copy it), and solve it.\n" + _tags_intro(True)
            + _tag("task", f"the user's request, {USER_VOICE}, with every detail needed to solve it; it must not "
                           "ask for tests, a main function or example usage")
            + _tag("solution", f"a short explanation, then the complete solution in one ```{block} code block. "
                               f"{NO_ENTRY_POINT} {ONE_BLOCK}")
            + _tests_rule(spec.language, "the solution") + _format(spec.language, "solution"))


def _fix_bug(spec: PromptSpec) -> str:
    name, block = NAMES[spec.language], fence(spec.language)
    return (_snippet_block(spec) + f"Write a short, self-contained {name} function or program inspired by it that "
            "contains ONE realistic logic bug (it must still compile).\n" + _tags_intro(True)
            + _tag("task", f"the user's message, {USER_VOICE}: their buggy code in a ```{block} code block and "
                           "what goes wrong")
            + _tag("buggy", "the buggy code only, exactly as it appears in the task")
            + _tag("solution", f"an explanation of the bug, then the complete corrected code in one ```{block} code "
                               f"block. {NO_ENTRY_POINT} {ONE_BLOCK}")
            + _tests_rule(spec.language, "the corrected code")
            + "\nThe tests must fail when they run after the buggy code instead." + _format(spec.language, "fix-bug"))


def _write_tests(spec: PromptSpec) -> str:
    name, block = NAMES[spec.language], fence(spec.language)
    return (_snippet_block(spec) + f"Write a short, self-contained {name} function or class inspired by it, "
            "then write thorough tests for it.\n" + _tags_intro(True)
            + _tag("task", f"the user's message, {USER_VOICE}, asking for tests and showing the code in a "
                           f"```{block} code block")
            + _tag("code", f"the code under test only, with no Markdown fences. {NO_ENTRY_POINT}")
            + _tests_rule(spec.language, "the code under test") + _format(spec.language, "write-tests"))


def _explain(spec: PromptSpec) -> str:
    name, block = NAMES[spec.language], fence(spec.language)
    return (_snippet_block(spec) + f"Adapt at most 40 lines of it into a self-contained {name} example and ask "
            "for an explanation of it.\n" + _tags_intro(False)
            + _tag("task", f"the user's question, {USER_VOICE}, including the code in a ```{block} code block")
            + _tag("explanation", "a clear, accurate explanation for a learner")
            + "Close every tag you open.")


def _translate(spec: PromptSpec) -> str:
    source, target = NAMES[spec.source_language or ""], NAMES[spec.language]
    return (_snippet_block(spec) + f"Write a short, self-contained {source} function or program inspired by it "
            f"(at most 40 lines), and ask for it to be translated into {target}.\n" + _tags_intro(True)
            + _tag("task", f"the user's message, {USER_VOICE}, asking to translate their {source} code into "
                           f"{target}, with the code in a ```{fence(spec.source_language or '')} code block")
            + _tag("solution", f"short notes, then the complete {target} code in one ```{fence(spec.language)} "
                               f"code block. {NO_ENTRY_POINT} {ONE_BLOCK}")
            + _tests_rule(spec.language, "the translated code") + _format(spec.language, "solution"))


_CODE_TEMPLATES = MappingProxyType({
    "implement": _implement, "fix-bug": _fix_bug, "write-tests": _write_tests, "explain": _explain,
    "translate": _translate,
})


def code_request(spec: PromptSpec) -> list[Message]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": _CODE_TEMPLATES[spec.task_type](spec)}]


def question_request(spec: PromptSpec) -> list[Message]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Write one question that {spec.persona} might ask about "
                                        f"{spec.seed_text}. The question should {STYLES[spec.task_type]}. "
                                        "Reply with only the question."}]


def answer_request(conversation: Sequence[Message]) -> list[Message]:
    return [{"role": "system", "content": ANSWER_SYSTEM}, *conversation]


def followup_request(spec: PromptSpec, conversation: Sequence[Message]) -> list[Message]:
    transcript = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in conversation)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Here is a conversation:\n\n{transcript}\n\nWrite the next follow-up "
                                        f"question {spec.persona} would ask. Reply with only the question."}]
