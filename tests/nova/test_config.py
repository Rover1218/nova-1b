from __future__ import annotations

import dataclasses

import pytest

from nova.config import (CHAT_DEBUG, CHAT_TRAIN, DEFAULT_PHASES, MODELS, NO_WEIGHTS, NOVA_1B, NOVA_TINY,
                         TRAIN_PRESETS, ChatData, ChatSettings, Phase, PhaseCompute, TrainConfig, compute_for,
                         compute_layout, config_hash, finish_early, micro_layout, parse_compute, parse_mix, phase_at,
                         with_overrides)


def test_nova_1b_has_about_0_97b_parameters():
    assert abs(NOVA_1B.param_count - 0.97e9) / 0.97e9 < 0.02


def test_model_registry_has_the_three_named_configs():
    assert set(MODELS) == {"nova-1b", "nova-debug", "nova-tiny"}


def test_model_config_rejects_heads_not_divisible_by_kv_heads():
    with pytest.raises(ValueError, match="multiple"):
        dataclasses.replace(NOVA_1B, n_kv_heads=3)


def test_default_steps_are_about_524k_tokens_in_both_phases():
    assert [p.seq_len * p.batch_seqs for p in DEFAULT_PHASES] == [524_288, 524_288]


def test_phase_at_switches_on_the_start_step():
    cfg = TrainConfig()
    assert phase_at(cfg, 54_999).name == "main"
    assert phase_at(cfg, 55_000).name == "anneal-long"


def test_train_config_rejects_phases_not_starting_at_zero():
    with pytest.raises(ValueError, match="step 0"):
        TrainConfig(phases=(Phase("late", 5, 16, 8, {"code": 1.0}),))


def test_train_config_rejects_a_phase_starting_after_the_end():
    with pytest.raises(ValueError, match="before total_steps"):
        TrainConfig(total_steps=50_000)


def test_micro_layout_splits_a_step_into_device_aligned_micro_batches():
    cfg = TrainConfig()
    assert micro_layout(cfg, cfg.phases[0], 8) == (16, 16)
    assert micro_layout(cfg, cfg.phases[1], 8) == (16, 8)


def test_micro_layout_refuses_micro_batches_that_do_not_fill_every_device():
    cfg = TrainConfig(micro_tokens=4_096)  # 1 sequence of 4,096 per micro-batch in phase 2
    with pytest.raises(ValueError, match="multiple of 8 devices"):
        micro_layout(cfg, cfg.phases[1], 8)


def test_config_hash_ignores_logging_and_time_budget_but_not_the_learning_rate():
    base = TrainConfig()
    assert config_hash(NOVA_1B, base) == config_hash(NOVA_1B, dataclasses.replace(base, log_every=1,
                                                                                   time_budget_seconds=60))
    assert config_hash(NOVA_1B, base) != config_hash(NOVA_1B, dataclasses.replace(base, peak_lr=1e-4))


def test_with_overrides_moves_the_last_phase_and_converts_hours():
    cfg = with_overrides(TrainConfig(), total_steps=64_000, anneal_start=54_500, time_budget_hours=1.5)
    assert (cfg.total_steps, cfg.phases[-1].start_step, cfg.time_budget_seconds) == (64_000, 54_500, 5_400)
    assert cfg.phases[0] == TrainConfig().phases[0]


def test_with_overrides_still_validates():
    with pytest.raises(ValueError):
        with_overrides(TrainConfig(), anneal_start=70_000)


def test_the_chat_preset_has_the_approved_settings():
    cfg = CHAT_TRAIN
    assert (cfg.peak_lr, cfg.warmup_steps, cfg.decay_start, cfg.eval_every) == (3e-5, 100, 100, 500)
    assert {(p.seq_len, p.batch_seqs) for p in cfg.phases} == {(4_096, 64)}
    assert (cfg.beta1, cfg.beta2, cfg.weight_decay, cfg.clip_norm, cfg.z_loss) == (0.9, 0.95, 0.1, 1.0, 1e-4)
    assert cfg.time_budget_seconds == 8 * 3600 + 15 * 60
    assert cfg.chat == ChatSettings((ChatData("sft", 1, True), ChatData("sft-qwen", 2, True),  # owner: wait for Qwen
                                     ChatData("sft-math", 2, False)), epochs=2)  # the math set never blocks
    assert micro_layout(cfg, cfg.phases[0], 8) == (8, 8)


def test_the_chat_preset_adds_the_math_set_as_optional():
    math = [d for d in CHAT_TRAIN.chat.mix if d.name == "sft-math"]
    assert math == [ChatData("sft-math", times=2, required=False)]


def test_the_pretraining_config_hash_is_unchanged():
    assert config_hash(MODELS["nova-1b"], TRAIN_PRESETS["full"]) == "71a029af02589d2b"


def test_the_chat_mix_and_epochs_are_part_of_the_fingerprint():
    base = config_hash(NOVA_TINY, CHAT_DEBUG)
    more = dataclasses.replace(CHAT_DEBUG, chat=ChatSettings((ChatData("sft"), ChatData("sft-qwen", 3, False))))
    longer = dataclasses.replace(CHAT_DEBUG, chat=dataclasses.replace(CHAT_DEBUG.chat, epochs=3))
    required = dataclasses.replace(CHAT_DEBUG, chat=ChatSettings((ChatData("sft"), ChatData("sft-qwen", 2, True),
                                                                  ChatData("sft-math", 2, True))))
    assert len({base, config_hash(NOVA_TINY, more), config_hash(NOVA_TINY, longer)}) == 3
    assert config_hash(NOVA_TINY, required) == base  # "required" changes what may be missing, not the training


def test_a_chat_run_needs_one_row_shape_in_every_phase():
    with pytest.raises(ValueError, match="same seq_len and batch_seqs"):
        dataclasses.replace(CHAT_DEBUG, phases=(Phase("chat-warmup", 0, 128, 8, NO_WEIGHTS),
                                                Phase("chat", 2, 256, 8, NO_WEIGHTS)))


@pytest.mark.parametrize("make", [lambda: ChatData("sft", 0), lambda: ChatData("", 1), lambda: ChatSettings(()),
                                  lambda: ChatSettings((ChatData("a"), ChatData("a"))),
                                  lambda: ChatSettings((ChatData("a"),), epochs=0)])
def test_invalid_chat_settings_are_refused(make):
    with pytest.raises(ValueError):
        make()


def test_parse_mix_reads_required_and_optional_datasets():
    assert parse_mix(["sft=1", "sft-qwen=2:optional", "skills=3"]) == (
        ChatData("sft", 1), ChatData("sft-qwen", 2, False), ChatData("skills", 3))


@pytest.mark.parametrize("bad", ["sft", "sft=x", "sft=2:maybe", "=2"])
def test_parse_mix_refuses_malformed_items(bad):
    with pytest.raises(ValueError, match="NAME=TIMES"):
        parse_mix([bad])


def test_with_overrides_replaces_the_mix_and_refuses_pretraining_length_options():
    mix = (ChatData("sft"),)
    assert with_overrides(CHAT_DEBUG, mix=mix).chat.mix == mix
    with pytest.raises(ValueError, match="only for chat"):
        with_overrides(TrainConfig(), mix=mix)
    with pytest.raises(ValueError, match="length from the data"):
        with_overrides(CHAT_DEBUG, total_steps=50)
    with pytest.raises(ValueError, match="length from the data"):
        with_overrides(CHAT_DEBUG, anneal_start=5)


def test_finish_early_cools_down_from_the_current_step():
    cfg = finish_early(TrainConfig(), 20_000)
    assert (cfg.total_steps, cfg.phases[-1].start_step) == (23_530, 20_000)  # ceil(20,000 / 0.85)
    assert config_hash(NOVA_1B, cfg) != config_hash(NOVA_1B, TrainConfig())


def test_finish_early_adds_at_most_10000_steps_and_never_runs_past_the_plan():
    long = with_overrides(TrainConfig(), total_steps=200_000, anneal_start=150_000)
    assert finish_early(long, 100_000).total_steps == 110_000  # 100,000 / 0.85 would be 117,648
    already = finish_early(TrainConfig(), 55_100)  # already annealing: keeps its start, ends sooner
    assert (already.total_steps, already.phases[-1].start_step) == (64_824, 55_000)


@pytest.mark.parametrize("step", [56_000, 60_000])
def test_finish_early_near_the_planned_end_changes_nothing_and_is_refused(step):
    with pytest.raises(ValueError, match="nothing to finish early"):
        finish_early(TrainConfig(), step)  # 56,000 / 0.85 is past 65,000: the plan itself


def test_compute_settings_and_read_ahead_are_not_part_of_the_fingerprint():
    faster = dataclasses.replace(TRAIN_PRESETS["full"], read_ahead=False,
                                 compute=(PhaseCompute("main", 131_072, remat=False),))
    assert config_hash(NOVA_1B, faster) == "71a029af02589d2b"


def test_compute_layout_without_settings_is_todays_micro_layout():
    full = TRAIN_PRESETS["full"]
    assert [compute_layout(full, p, 8) for p in full.phases] == [(16, 16), (16, 8)]
    assert compute_for(full, full.phases[1]) == PhaseCompute("anneal-long", None, remat=True)


def test_compute_layout_joins_drawn_micro_batches_into_bigger_pieces():
    full = with_overrides(TRAIN_PRESETS["full"], compute=(PhaseCompute("main", 131_072),
                                                          PhaseCompute("anneal-long", 262_144)))
    assert [compute_layout(full, p, 8) for p in full.phases] == [(4, 64), (2, 64)]


@pytest.mark.parametrize(("compute", "message"), [
    ((PhaseCompute("main", 40_000),), "multiple of"),
    ((PhaseCompute("main", 0),), "multiple of"),
    ((PhaseCompute("nope", 65_536),), "'nope'"),
    ((PhaseCompute("main", 65_536), PhaseCompute("main", remat=False)), "more than once"),
])
def test_compute_settings_that_name_no_phase_or_no_whole_micro_batches_are_refused(compute, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(TRAIN_PRESETS["full"], compute=compute)


def test_compute_pieces_that_do_not_fit_the_batch_are_refused():
    full = with_overrides(TRAIN_PRESETS["full"], compute=(PhaseCompute("main", 1_048_576),))  # 512 sequences
    with pytest.raises(ValueError, match="256"):
        compute_layout(full, full.phases[0], 8)


def test_parse_compute_reads_the_size_and_the_recompute_switch():
    assert parse_compute(["main=131072", "anneal-long=65536:no-remat"]) == (
        PhaseCompute("main", 131_072), PhaseCompute("anneal-long", 65_536, remat=False))


@pytest.mark.parametrize("bad", ["main", "main=big", "main=65536:fast", "=65536"])
def test_parse_compute_refuses_malformed_items(bad):
    with pytest.raises(ValueError, match="--compute"):
        parse_compute([bad])
