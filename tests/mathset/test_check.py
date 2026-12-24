from __future__ import annotations

from llmdata.mathset.check import INSTRUCTION, answers_match, drop_reason, kept_solution, user_prompt


def test_answers_match_numbers_written_differently():
    for got, ref in [("1,000", "1000"), ("$16", "16"), ("\\$16", "16"), ("16.0", "16"), ("\\frac{2}{7}", "2/7"),
                     ("\\dfrac{1}{2}", "0.5"), ("-7", "-7"), ("18 \\text{ dollars}", "18"), ("16.", "16"),
                     ("-\\frac{2}{7}", "-2/7"), ("\\frac{-2}{7}", "-2/7")]:
        assert answers_match(got, ref), (got, ref)
    assert not answers_match("17", "18") and not answers_match("x + 1", "2")


def test_numbers_split_by_words_or_spaces_are_not_joined_into_one():
    assert not answers_match("16 \\text{ and } 20", "1620")  # two answers, not one thousand six hundred twenty
    assert not answers_match("1 \\text{ hour } 30 \\text{ minutes}", "130")
    assert not answers_match("2 3/4", "23/4")  # a mixed number is not 23/4
    assert answers_match("1 000", "1000") and answers_match("1\\,000", "1000")  # thousands written with a space
    assert answers_match("- 7", "-7")


def test_only_the_solution_after_think_counts():
    out = "<think>maybe \\boxed{5}</think>7 pens cost 84. 100 - 84 = 16.\n\n**Final Answer**\n\\[\n\\boxed{16}\n\\]"
    assert drop_reason(out, "16") is None
    assert kept_solution(out, "16") == "7 pens cost 84. 100 - 84 = 16.\n\nThe answer is 16."


def test_a_cut_off_answer_or_a_box_only_in_the_thinking_is_dropped():
    assert drop_reason("<think>long thinking \\boxed{16}", "16") == "no_think_end"
    assert drop_reason("<think>\\boxed{16}</think>So it is 16.", "16") == "boxed_count"
    assert drop_reason("<think>x</think>\\boxed{16} or \\boxed{17}", "16") == "boxed_count"


def test_wrong_cjk_identity_repetition_and_length_are_dropped():
    ok = "Total is 16.\n\\boxed{16}"
    assert drop_reason("<think>x</think>" + ok.replace("16}", "15}"), "16") == "wrong"
    assert drop_reason("<think>x</think>答案 " + ok, "16") == "cjk"
    assert drop_reason("<think>x</think>As DeepSeek, " + ok, "16") == "identity"
    line = "Add the two numbers together carefully.\n"
    assert drop_reason("<think>x</think>" + line * 3 + ok, "16") == "repetitive"
    assert drop_reason("<think>x</think>" + "a" * 5_000 + ok, "16") == "too_long"


def test_the_prompt_is_the_question_and_deepseeks_instruction():
    assert user_prompt(" What is 2+2? ") == "What is 2+2?\n" + INSTRUCTION
    assert INSTRUCTION == "Please reason step by step, and put your final answer within \\boxed{}."


def test_an_inline_box_keeps_its_working():
    out = "<think>x</think>She has 16 - 3 - 4 = 9 eggs, so she makes 9 \\times 2 = \\boxed{18} dollars."
    assert kept_solution(out, "18") == ("She has 16 - 3 - 4 = 9 eggs, so she makes 9 \\times 2 = 18 dollars.\n\n"
                                        "The answer is 18.")


def test_a_box_inside_a_display_equation_keeps_the_equation_whole():
    out = "<think>x</think>1. Eggs left: 9.\n2. **Earnings:**\n   \\[\n   9 \\times 2 = \\boxed{18}\n   \\]"
    assert kept_solution(out, "18") == ("1. Eggs left: 9.\n2. **Earnings:**\n   \\[\n   9 \\times 2 = 18\n   \\]\n\n"
                                        "The answer is 18.")


def test_only_a_real_final_answer_heading_is_cut_and_a_bare_answer_block_goes():
    out = "<think>x</think>To find the final answer, first add 4 + 12 = 16 eggs.\n\\[\n\\boxed{16}\n\\]"
    assert kept_solution(out, "16") == "To find the final answer, first add 4 + 12 = 16 eggs.\n\nThe answer is 16."
    out = "<think>x</think>She adds 4 + 12 = 16 eggs.\n\n**Final Answer:** \\boxed{16}"
    assert kept_solution(out, "16") == "She adds 4 + 12 = 16 eggs.\n\nThe answer is 16."


def test_a_solution_with_no_working_is_dropped():
    assert drop_reason("<think>x</think>\\boxed{16}", "16") == "no_steps"
    assert drop_reason("<think>x</think>It is \\boxed{16}.", "16") == "no_steps"
    assert drop_reason("<think>x</think>Add 4 and 12 to get \\boxed{16}.", "16") is None


def test_an_answer_cut_off_at_the_length_limit_is_dropped_even_after_its_box():
    out = "<think>x</think>She adds 4 and 12 to get \\boxed{16}. Then she also checks the"
    assert drop_reason(out, "16") is None  # the text alone looks fine
    assert drop_reason(out, "16", finish_reason="length") == "cut_off"
    assert kept_solution(out, "16", finish_reason="length") is None
    assert kept_solution(out, "16", finish_reason="stop") is not None
