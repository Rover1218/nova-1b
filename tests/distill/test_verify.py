from __future__ import annotations

import itertools
import json

import pyarrow.parquet as pq
import pytest

from llmdata.distill.sandbox import RunResult
from llmdata.distill.verify import (Deduplicator, ToolchainError, check_chat, check_code, check_record,
                                    check_shards, finalize, raw_shards, text_problem)
from tests.distill.helpers import FENCE, implement_output

CHAT = [{"role": "user", "content": "What is rain?"}, {"role": "assistant", "content": "Water falling from clouds."}]


def code_record(output, task_type="implement", language="python", index=0):
    return {"index": index, "kind": "code", "language": language, "task_type": task_type, "output": output,
            "teacher": "T", "revision": "R"}


def chat_record(conversation=CHAT, index=1):
    return {"index": index, "kind": "chat", "language": "english", "task_type": "short-fact",
            "conversation": conversation, "teacher": "T", "revision": "R"}


def fix_output(test="assert add(2, 3) == 5", buggy="def add(a, b):\n    return a - b", shown=None):
    return ("<task>This add function is wrong:\n\n" + f"{FENCE}python\n{shown or buggy}\n{FENCE}</task>\n"
            f"<buggy>{buggy}</buggy>\n"
            f"<solution>It subtracts instead of adding.\n\n{FENCE}python\ndef add(a, b):\n    return a + b\n{FENCE}"
            f"</solution>\n<tests>{test}\n</tests>")


def test_implement_passes_when_its_tests_pass():
    verdict = check_code(code_record(implement_output()))
    assert verdict.reason == "ok"
    assert verdict.messages[0]["content"].startswith("Write a function add") and "```python" in verdict.messages[1]["content"]


def test_implement_fails_when_its_tests_fail():
    assert check_code(code_record(implement_output(test="assert add(2, 3) == 6"))).reason == "tests_fail"


def test_tests_that_bring_their_own_copy_of_the_code_are_rejected():
    output = implement_output(test="def add(a, b):\n    return 5\n\nassert add(2, 3) == 5")
    assert check_code(code_record(output)).reason == "tests_do_not_use_solution"


def test_tests_that_load_the_solution_from_another_file_still_run():
    output = implement_output(test="from solution import add\n\nassert add(2, 3) == 5")
    assert check_code(code_record(output)).reason == "ok"


def test_a_solution_needs_exactly_one_code_block():
    output = implement_output().replace(f"{FENCE}python\n", "").replace(f"\n{FENCE}</solution>", "</solution>")
    assert check_code(code_record(output)).reason == "no_single_code_block"


def test_missing_tags_are_rejected():
    assert check_code(code_record("<task>only a task</task>")).reason == "bad_tags"


def test_a_fix_is_kept_only_if_the_tests_catch_the_bug():
    assert check_code(code_record(fix_output(), task_type="fix-bug")).reason == "ok"
    weak = fix_output(test="assert add(0, 0) == 0")  # also passes on the buggy code
    assert check_code(code_record(weak, task_type="fix-bug")).reason == "buggy_pass"


def test_write_tests_must_test_the_given_code_and_pass():
    output = ("<task>Write tests for:\n\n" + f"{FENCE}python\ndef double(x):\n    return 2 * x\n{FENCE}</task>\n"
              "<code>def double(x):\n    return 2 * x</code>\n"
              "<tests>assert double(4) == 8\n</tests>")
    verdict = check_code(code_record(output, task_type="write-tests"))
    assert verdict.reason == "ok" and "assert double(4) == 8" in verdict.messages[1]["content"]
    other = output.replace("<code>def double(x):\n    return 2 * x</code>", "<code>def triple(x):\n    return 3 * x</code>")
    assert check_code(code_record(other, task_type="write-tests")).reason == "tests_fail"


def test_explanations_and_markdown_are_not_run():
    never = lambda language, program: pytest.fail("must not run")  # noqa: E731
    explain = "<task>What does x = 1 do?</task><explanation>It binds 1 to x.</explanation>"
    assert check_code(code_record(explain, task_type="explain"), run=never).reason == "ok"
    doc = "<task>Write a README intro.</task><solution># Tool\n\nIt does things.</solution>"
    assert check_code(code_record(doc, language="markdown"), run=never).reason == "ok"


def test_other_languages_use_the_runner_for_their_language():
    seen = []
    record = code_record(implement_output().replace("python", "go"), language="go")
    check_code(record, run=lambda language, program: seen.append(language) or RunResult("pass"))
    assert seen == ["go", "go"]  # the tests, then the tests without the solution


def test_chat_conversations_must_be_valid():
    assert check_chat(chat_record()).reason == "ok"
    assert check_chat(chat_record(conversation=[{"role": "user", "content": "hi"}])).reason == "invalid_conversation"


@pytest.mark.parametrize(("content", "problem"), [
    ("I am Qwen, made by Alibaba Cloud.", "identity"),
    ("As an AI developed by a lab, I think so.", "identity"),
    ("I'm sorry, but I can't help with that.", "refusal"),
    (f"{FENCE}python\nx = 1", "unclosed_fence"),
    ("Done.</solution>", "leftover_tags"),
])
def test_text_problems(content, problem):
    assert text_problem([CHAT[0], {"role": "assistant", "content": content}]) == problem
    assert check_record(chat_record([CHAT[0], {"role": "assistant", "content": content}])).reason == problem


def test_a_clean_conversation_has_no_text_problem():
    assert text_problem(CHAT) is None


def test_duplicates_and_near_duplicates_are_dropped():
    dedupe = Deduplicator()
    base = ("Write a Python function that takes a list of integers and returns the largest even number in it. "
            "If the list is empty or has no even numbers, return None. The function must not modify the input "
            "list and should run in linear time over the length of the list.")
    assert not dedupe.is_duplicate("1", base)
    assert dedupe.is_duplicate("2", "  " + base.upper())
    assert dedupe.is_duplicate("3", base + " Add a docstring.")
    assert not dedupe.is_duplicate("4", "Explain how a hash map handles collisions, with an example in Go.")


def write_raw(folder, records, shard=0, meta=None):
    (folder / "raw").mkdir(parents=True, exist_ok=True)
    if meta is not False:
        (folder / "raw" / "meta.json").write_text(json.dumps(meta or {"teacher": "T", "revision": "R"}),
                                                  encoding="utf-8")
    (folder / "raw" / f"raw-{shard:05d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records),
                                                            encoding="utf-8")


def test_raw_shards_take_each_file_name_once_and_skip_partial_files(tmp_path):
    write_raw(tmp_path / "a", [chat_record()])
    write_raw(tmp_path / "b", [chat_record()])
    (tmp_path / "b" / "raw" / "raw-00001.partial").write_text("half a shard", encoding="utf-8")
    assert [p.name for p in raw_shards([tmp_path / "a", tmp_path / "b"])] == ["raw-00000.jsonl"]


def test_checking_is_resumable_shard_by_shard(tmp_path):
    write_raw(tmp_path / "gen", [chat_record(index=1)], shard=0)
    write_raw(tmp_path / "gen", [chat_record(index=3)], shard=1)
    clock = itertools.count()
    first = check_shards([tmp_path / "gen"], tmp_path / "s1", deadline=1, clock=lambda: next(clock))
    assert first == {"copied": 0, "checked": 1, "remaining": 1, "stopped": "time_budget"}
    second = check_shards([tmp_path / "gen"], tmp_path / "s2", previous=[tmp_path / "s1"])
    assert second == {"copied": 1, "checked": 1, "remaining": 0, "stopped": "complete"}
    rows = [json.loads(line) for line in (tmp_path / "s2" / "checked" / "checked-00001.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert rows == [{"index": 3, "kind": "chat", "language": "english", "task_type": "short-fact", "teacher": "T",
                     "revision": "R", "reason": "ok", "messages": CHAT}]


def test_finalize_writes_kept_conversations_and_a_report(tmp_path, tiny_tok):
    long_answer = "word " * 5_000
    write_raw(tmp_path / "gen", [
        code_record(implement_output(), index=0),
        code_record(implement_output(test="assert add(2, 3) == 6"), index=2),
        chat_record(index=1),
        chat_record([CHAT[0], {"role": "assistant", "content": "Water drops."}], index=3),  # duplicate question
        chat_record([{"role": "user", "content": "Tell me a long story."},
                     {"role": "assistant", "content": long_answer}], index=4),
    ])
    check_shards([tmp_path / "gen"], tmp_path / "checked", workers=2)
    report = finalize([tmp_path / "gen"], [tmp_path / "checked"], tmp_path / "out", tiny_tok)
    rows = pq.read_table(tmp_path / "out" / "verified" / "verified-00000.parquet").to_pylist()
    assert [row["index"] for row in rows] == [0, 1] and rows[1]["messages"] == CHAT
    assert (report["records"], report["kept"]) == (5, 2)
    assert report["by_group"]["code/python/implement"] == {"ok": 1, "tests_fail": 1}
    assert report["by_group"]["chat/english/short-fact"] == {"duplicate": 1, "ok": 1, "too_long": 1}
    assert report["pass_rate"]["code/python/implement"] == 0.5 and report["teachers"] == ["T@R"]
    assert json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8")) == report


def test_finalize_refuses_until_every_shard_is_checked(tmp_path, tiny_tok):
    write_raw(tmp_path / "gen", [chat_record(index=1)], shard=0)
    check_shards([tmp_path / "gen"], tmp_path / "checked")
    write_raw(tmp_path / "gen", [chat_record(index=3)], shard=1)
    with pytest.raises(ValueError, match="1 raw shards are not checked yet"):
        finalize([tmp_path / "gen"], [tmp_path / "checked"], tmp_path / "out", tiny_tok)


def test_checking_needs_raw_shards_and_finalize_a_fresh_output(tmp_path, tiny_tok):
    with pytest.raises(FileNotFoundError, match="no raw shards"):
        check_shards([tmp_path], tmp_path / "out")
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "x").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        finalize([tmp_path], [tmp_path], tmp_path / "used", tiny_tok)


def test_tests_that_never_call_the_solution_are_rejected():
    output = implement_output(test="def test_add():\n    assert add(2, 3) == 6")  # defined, never called
    assert check_code(code_record(output)).reason == "tests_do_not_use_solution"


def test_a_caught_assertion_that_only_prints_is_a_failure():
    output = implement_output(code="def add(a, b):\n    return a - b",
                              test="try:\n    assert add(2, 3) == 5\nexcept AssertionError:\n    print('Test failed')")
    assert check_code(code_record(output)).reason == "tests_fail"


def test_a_fix_whose_buggy_code_is_not_in_the_task_is_rejected():
    output = fix_output(shown="def add(a, b):\n    return a * b")
    assert check_code(code_record(output, task_type="fix-bug")).reason == "buggy_not_in_task"


def test_a_buggy_version_that_does_not_compile_is_not_a_real_bug():
    output = fix_output(buggy="def add(a, b)\n    return a - b")
    assert check_code(code_record(output, task_type="fix-bug")).reason == "buggy_compile_error"


def test_truncated_teacher_output_is_dropped():
    assert check_record({**code_record(implement_output()), "truncated": True}).reason == "truncated"
    assert check_record({**chat_record(), "truncated": True}).reason == "truncated"


def test_a_crash_while_checking_one_record_is_recorded_not_raised():
    def explode(language, program):
        raise OSError("disk hiccup")

    assert check_record(code_record(implement_output()), run=explode).reason == "check_error"


def test_a_missing_toolchain_stops_checking_instead_of_dropping_data():
    with pytest.raises(ToolchainError, match="python"):
        check_record(code_record(implement_output()),
                     run=lambda language, program: RunResult("missing_toolchain", "no python"))


def test_checking_refuses_shards_from_two_runs_or_without_an_identity(tmp_path):
    write_raw(tmp_path / "a", [chat_record()], meta={"teacher": "X"})
    write_raw(tmp_path / "b", [chat_record(index=3)], shard=1, meta={"teacher": "Y"})
    with pytest.raises(ValueError, match="different run"):
        check_shards([tmp_path / "a", tmp_path / "b"], tmp_path / "out1")
    write_raw(tmp_path / "c", [chat_record()], meta=False)
    with pytest.raises(ValueError, match="meta.json"):
        check_shards([tmp_path / "c"], tmp_path / "out2")


def test_checked_results_from_another_run_are_refused(tmp_path, tiny_tok):
    write_raw(tmp_path / "x", [chat_record()], meta={"teacher": "X"})
    check_shards([tmp_path / "x"], tmp_path / "checked-x")
    write_raw(tmp_path / "y", [chat_record()], meta={"teacher": "Y"})
    with pytest.raises(ValueError, match="different run"):
        check_shards([tmp_path / "y"], tmp_path / "checked-y", previous=[tmp_path / "checked-x"])
    with pytest.raises(ValueError, match="different run"):
        finalize([tmp_path / "y"], [tmp_path / "checked-x"], tmp_path / "out", tiny_tok)


def test_a_check_is_not_started_when_it_would_overrun_the_deadline(tmp_path):
    write_raw(tmp_path / "gen", [chat_record(index=1)], shard=0)
    write_raw(tmp_path / "gen", [chat_record(index=3)], shard=1)
    clock = iter([0, 10, 10, 10, 10])  # the first shard takes 10; a second would end past the deadline of 20
    result = check_shards([tmp_path / "gen"], tmp_path / "out", deadline=20, clock=lambda: next(clock))
    assert (result["checked"], result["stopped"]) == (1, "time_budget")


def test_written_tests_are_shown_as_tests_in_the_language_they_are_written_in():
    output = ("<task>Write tests for this query:\n\n" + f"{FENCE}sql\nSELECT a + b FROM t\n{FENCE}</task>\n"
              "<code>SELECT a + b FROM t</code>\n"
              "<tests>import sqlite3\n\ncon = sqlite3.connect(':memory:')\ncon.execute('CREATE TABLE t (a, b)')\n"
              "con.execute('INSERT INTO t VALUES (2, 3)')\nassert con.execute(SOLUTION_SQL).fetchone()[0] == 5\n</tests>")
    verdict = check_code(code_record(output, task_type="write-tests", language="sql"))
    answer = verdict.messages[1]["content"]
    assert verdict.reason == "ok" and answer.startswith("Here are tests for this code") and f"{FENCE}python\n" in answer


def test_a_solution_whose_closing_fence_is_missing_still_counts_and_is_shown_closed():
    # Qwen often drops the closing ``` together with </solution>.
    output = ("<task>Write a function add(a, b) that returns the sum of two numbers.</task>\n"
              f"<solution>Use the + operator.\n\n{FENCE}python\ndef add(a, b):\n    return a + b\n"
              "<tests>\nassert add(2, 3) == 5\n</tests>")
    verdict = check_record(code_record(output))
    assert verdict.reason == "ok" and verdict.messages[1]["content"].endswith(f"return a + b\n{FENCE}")


def test_a_failed_check_keeps_the_end_of_the_programs_output(tmp_path):
    failing = code_record(implement_output(test="assert add(2, 3) == 6"), index=0)
    assert "AssertionError" in check_code(failing).detail
    write_raw(tmp_path / "gen", [failing, chat_record(index=1)])
    check_shards([tmp_path / "gen"], tmp_path / "out")
    rows = [json.loads(line) for line in (tmp_path / "out" / "checked" / "checked-00000.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert "AssertionError" in rows[0]["detail"] and len(rows[0]["detail"]) <= 600 and "detail" not in rows[1]


@pytest.mark.parametrize("copied", [
    "The user's request: the buggy code in a ```python code block and what goes wrong.",
    "The user's request, including the Python code in a ```python code block.",
    "The request as a user would write it, with every detail needed to solve it.",
    "A message from a user who shows their buggy code and says what goes wrong.",
])
def test_a_task_that_copies_our_instructions_is_dropped(copied):
    # In the trial Qwen pasted our tag description as the task (29% of fix-bug, 52% of translate answers).
    output = implement_output().replace("Write a function add(a, b) that returns the sum of two numbers.", copied)
    assert check_code(code_record(output)).reason == "task_is_instructions"


def test_checking_writes_a_summary_of_the_shards_it_checked(tmp_path):
    write_raw(tmp_path / "gen", [code_record(implement_output(), index=0),
                                 code_record(implement_output(test="assert add(2, 3) == 6"), index=2),
                                 chat_record(index=1)])
    check_shards([tmp_path / "gen"], tmp_path / "s1", workers=2)
    summary = json.loads((tmp_path / "s1" / "summary.json").read_text(encoding="utf-8"))
    assert summary["checked_shards"] == ["checked-00000.jsonl"]
    assert (summary["checked_total"], summary["raw_total"]) == (1, 1)
    assert summary["rows"] == {"code:python": [1, 2], "chat": [1, 1]}
    assert summary["reasons"] == {"code:python": {"tests_fail": 1}}
    assert summary["kept_chars"]["chat"] == len("What is rain?") + len("Water falling from clouds.")
    assert summary["kept_chars"]["code"] > 0


def test_a_summary_covers_only_this_sessions_shards(tmp_path):
    write_raw(tmp_path / "gen", [chat_record(index=1)], shard=0)
    check_shards([tmp_path / "gen"], tmp_path / "s1")
    write_raw(tmp_path / "gen", [chat_record(index=3)], shard=1)
    check_shards([tmp_path / "gen"], tmp_path / "s2", previous=[tmp_path / "s1"])
    summary = json.loads((tmp_path / "s2" / "summary.json").read_text(encoding="utf-8"))
    assert summary["checked_shards"] == ["checked-00001.jsonl"] and summary["checked_total"] == 2
    assert summary["rows"] == {"chat": [1, 1]}


def test_finalize_writes_sample_conversations_for_a_person_to_read(tmp_path, tiny_tok):
    questions = ["Why is the sky blue?", "How do vaccines train the immune system?", "What causes ocean tides?"]
    write_raw(tmp_path / "gen", [chat_record([{"role": "user", "content": q}, {"role": "assistant", "content": "A."}],
                                             index=2 * i + 1) for i, q in enumerate(questions)])
    check_shards([tmp_path / "gen"], tmp_path / "checked")
    report = finalize([tmp_path / "gen"], [tmp_path / "checked"], tmp_path / "out", tiny_tok)
    text = (tmp_path / "out" / "samples.md").read_text(encoding="utf-8")
    assert text.count("**User:**") == min(20, report["kept"]) >= 1
