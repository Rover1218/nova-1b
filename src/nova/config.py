"""Nova model and training configuration (immutable)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class ModelConfig:
    """Shape of a Llama-style decoder (RMSNorm, RoPE, GQA attention, SwiGLU, tied embedding)."""

    name: str
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_dim: int
    rope_theta: float = 500_000.0
    norm_eps: float = 1e-5
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")

    @property
    def param_count(self) -> int:
        d, h, kv, hd, f = self.d_model, self.n_heads, self.n_kv_heads, self.head_dim, self.ffn_dim
        per_layer = d * h * hd + 2 * d * kv * hd + h * hd * d + 3 * d * f + 2 * d
        return self.n_layers * per_layer + self.vocab_size * d + d

    def flops_per_token(self, seq_len: int) -> int:
        """Training FLOPs per token: 6 x parameters plus causal attention scores."""
        return 6 * self.param_count + 12 * self.n_layers * self.n_heads * self.head_dim * seq_len


NOVA_1B = ModelConfig("nova-1b", vocab_size=32_768, d_model=2_048, n_layers=20, n_heads=16, n_kv_heads=4,
                      head_dim=128, ffn_dim=5_632)
NOVA_DEBUG = ModelConfig("nova-debug", vocab_size=32_768, d_model=256, n_layers=4, n_heads=4, n_kv_heads=2,
                         head_dim=64, ffn_dim=704)
NOVA_TINY = ModelConfig("nova-tiny", vocab_size=512, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                        head_dim=16, ffn_dim=192)
MODELS = MappingProxyType({m.name: m for m in (NOVA_1B, NOVA_DEBUG, NOVA_TINY)})


@dataclass(frozen=True)
class Phase:
    """A stretch of training with one context length, batch shape and data mix (group -> weight)."""

    name: str
    start_step: int
    seq_len: int
    batch_seqs: int
    weights: Mapping[str, float]


@dataclass(frozen=True)
class PhaseCompute:
    """How the TPU processes one phase's steps. Not part of the fingerprint: the batches and the maths stay the same.

    ``piece_tokens``: the drawn micro-batches (``micro_tokens`` each) are joined into pieces of this many tokens
    before the TPU sees them (None: today's ``micro_tokens``). ``remat``: recompute each layer in the backward pass
    (saves memory for about a third more work).
    """

    phase: str
    piece_tokens: int | None = None
    remat: bool = True


@dataclass(frozen=True)
class ChatData:
    """One dataset of the chat fine-tuning mix: the folder holding its SFT arrays, and its passes per epoch."""

    name: str
    times: int = 1
    required: bool = True  # False: a dataset that is not attached is skipped with a warning

    def __post_init__(self) -> None:
        if not self.name or self.times < 1:
            raise ValueError(f"chat dataset {self.name!r} needs a name and at least 1 pass per epoch")


@dataclass(frozen=True)
class ChatSettings:
    """Chat fine-tuning: whole conversations packed into rows (nova.chat_data), ``epochs`` times over."""

    mix: tuple[ChatData, ...]
    epochs: int = 2
    data: tuple[tuple[str, str], ...] = ()  # (name, content digest) of each dataset, set by resolve_chat

    def __post_init__(self) -> None:
        names = [d.name for d in self.mix]
        if not names or len(set(names)) != len(names) or self.epochs < 1:
            raise ValueError("a chat mix needs at least one dataset, each named once, and at least 1 epoch")


MAIN_WEIGHTS = MappingProxyType({"code": 0.465, "web": 0.38, "textbooks": 0.105, "math": 0.05})
ANNEAL_WEIGHTS = MappingProxyType({"code": 0.45, "web": 0.25, "textbooks": 0.20, "math": 0.10})
DEFAULT_PHASES = (
    Phase("main", 0, 2_048, 256, MAIN_WEIGHTS),
    Phase("anneal-long", 55_000, 4_096, 128, ANNEAL_WEIGHTS),
)


@dataclass(frozen=True)
class TrainConfig:
    total_steps: int = 65_000
    warmup_steps: int = 2_000
    phases: tuple[Phase, ...] = DEFAULT_PHASES
    peak_lr: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    clip_norm: float = 1.0
    z_loss: float = 1e-4
    micro_tokens: int = 32_768
    loss_chunk: int = 512
    seed: int = 20261013
    log_every: int = 10
    eval_every: int = 1_000
    val_windows: int = 32
    time_budget_seconds: float = 8 * 3600 + 15 * 60
    spike_factor: float = 10.0
    peak_flops_per_device: float = 197e12
    chat: ChatSettings | None = None  # set: chat fine-tuning on packed conversations instead of pretraining
    compute: tuple[PhaseCompute, ...] = ()  # per-phase compute settings; a phase without one runs as before
    read_ahead: bool = True  # prepare the next step's batch while the current step trains

    def __post_init__(self) -> None:
        starts = [p.start_step for p in self.phases]
        if not self.phases or starts[0] != 0 or starts != sorted(set(starts)):
            raise ValueError("phases must start at step 0 and have strictly increasing start steps")
        if starts[-1] >= self.total_steps:
            raise ValueError("every phase must start before total_steps")
        if not 0 < self.warmup_steps <= self.decay_start:
            raise ValueError("warmup must end before the learning-rate decay starts")
        if self.chat is not None and len({(p.seq_len, p.batch_seqs) for p in self.phases}) != 1:
            raise ValueError("a chat run packs one row shape: every phase needs the same seq_len and batch_seqs")
        self._check_compute()

    def _check_compute(self) -> None:
        names, seen = [p.name for p in self.phases], set()
        for entry in self.compute:
            if entry.phase not in names:
                raise ValueError(f"compute settings name phase {entry.phase!r}, which this config does not have; "
                                 f"phases: {names}")
            if entry.phase in seen:
                raise ValueError(f"compute settings name phase {entry.phase!r} more than once")
            seen.add(entry.phase)
            if entry.piece_tokens is not None and (entry.piece_tokens <= 0 or entry.piece_tokens % self.micro_tokens):
                raise ValueError(f"phase {entry.phase!r}: a compute piece of {entry.piece_tokens} tokens must be a "
                                 f"positive multiple of micro_tokens ({self.micro_tokens})")

    @property
    def decay_start(self) -> int:
        """Learning-rate decay starts with the last phase; a single-phase run never decays."""
        return self.phases[-1].start_step if len(self.phases) > 1 else self.total_steps


def phase_at(cfg: TrainConfig, step: int) -> Phase:
    return [p for p in cfg.phases if p.start_step <= step][-1]


def micro_layout(cfg: TrainConfig, phase: Phase, n_devices: int) -> tuple[int, int]:
    """(micro-steps per optimizer step, sequences per micro-step) for gradient accumulation."""
    micro_seqs = max(cfg.micro_tokens // phase.seq_len, 1)
    if phase.batch_seqs % micro_seqs or micro_seqs % n_devices:
        raise ValueError(f"phase {phase.name!r}: {micro_seqs} sequences per micro-step must divide "
                         f"{phase.batch_seqs} and be a multiple of {n_devices} devices")
    return phase.batch_seqs // micro_seqs, micro_seqs


def compute_for(cfg: TrainConfig, phase: Phase) -> PhaseCompute:
    """The phase's compute settings (today's, when the config has none for it)."""
    return next((c for c in cfg.compute if c.phase == phase.name), PhaseCompute(phase.name))


def compute_layout(cfg: TrainConfig, phase: Phase, n_devices: int) -> tuple[int, int]:
    """(compute pieces per optimizer step, sequences per piece): the drawn micro-batches joined for the TPU."""
    n_draw, rows_draw = micro_layout(cfg, phase, n_devices)
    piece = compute_for(cfg, phase).piece_tokens
    if piece is None:
        return n_draw, rows_draw
    rows = piece // phase.seq_len
    if rows < rows_draw or rows % rows_draw or phase.batch_seqs % rows or rows % n_devices:
        raise ValueError(f"phase {phase.name!r}: compute pieces of {piece} tokens hold {rows} sequences, which must "
                         f"be a multiple of the {rows_draw} drawn together, divide {phase.batch_seqs} and be a "
                         f"multiple of {n_devices} devices")
    return phase.batch_seqs // rows, rows


def config_hash(model: ModelConfig, train: TrainConfig) -> str:
    """Fingerprint of everything that defines the training trajectory (not logging or time limits)."""
    identity = {
        "model": dataclasses.asdict(model),
        "phases": [[p.name, p.start_step, p.seq_len, p.batch_seqs, dict(p.weights)] for p in train.phases],
        **{k: getattr(train, k) for k in ("total_steps", "warmup_steps", "peak_lr", "beta1", "beta2", "eps",
                                          "weight_decay", "clip_norm", "z_loss", "seed")},
    }
    if train.chat is not None:  # only chat runs carry it, so pretraining fingerprints stay as they were
        identity["chat"] = {"mix": [[d.name, d.times] for d in train.chat.mix], "epochs": train.chat.epochs,
                            "data": [list(item) for item in train.chat.data]}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


DEBUG_TRAIN = TrainConfig(
    total_steps=300, warmup_steps=30,
    phases=(Phase("main", 0, 128, 32, MAIN_WEIGHTS), Phase("anneal-long", 250, 256, 16, ANNEAL_WEIGHTS)),
    micro_tokens=2_048, loss_chunk=64, eval_every=100, val_windows=8, time_budget_seconds=3_600,
)
NO_WEIGHTS: Mapping[str, float] = MappingProxyType({})  # chat phases draw from the chat mix, not pretraining groups
# Both required (owner, 2026-10-16): without the Qwen data the run stops before training rather than going on
# without it; fine-tuning without it on purpose is `--mix sft=1`.
# The math set (llm-sft-math, owner 2026-11-02) is optional: fine-tuning goes ahead without it if it is late.
CHAT_MIX = (ChatData("sft"), ChatData("sft-qwen", times=2), ChatData("sft-math", times=2, required=False))
CHAT_TRAIN = TrainConfig(
    total_steps=6_400,  # placeholder: nova.chat_data.resolve_chat sets the steps the attached data fills
    warmup_steps=100,
    # Two phases with one shape, so the existing WSD schedule decays linearly from step 100 to the end.
    phases=(Phase("chat-warmup", 0, 4_096, 64, NO_WEIGHTS), Phase("chat", 100, 4_096, 64, NO_WEIGHTS)),
    peak_lr=3e-5, eval_every=500, chat=ChatSettings(CHAT_MIX, epochs=2),
)
CHAT_DEBUG = TrainConfig(
    total_steps=10, warmup_steps=2,
    phases=(Phase("chat-warmup", 0, 128, 8, NO_WEIGHTS), Phase("chat", 2, 128, 8, NO_WEIGHTS)),
    micro_tokens=1_024, loss_chunk=64, log_every=2, eval_every=4, val_windows=4, time_budget_seconds=3_600,
    chat=ChatSettings(CHAT_MIX, epochs=2),
)
# The honesty round (docs/06-honesty-round.md): a short, gentle extra training of the
# finished chat model. The new examples are few and short, so they are repeated to about 12% of the tokens.
HONEST_TRAIN = TrainConfig(
    total_steps=150,  # placeholder: nova.chat_data.resolve_chat sets the steps the attached data fills
    warmup_steps=15,
    phases=(Phase("chat-warmup", 0, 4_096, 64, NO_WEIGHTS), Phase("chat", 15, 4_096, 64, NO_WEIGHTS)),
    peak_lr=2e-5, eval_every=25, chat=ChatSettings((ChatData("sft-honest", times=6), ChatData("sft-replay")), epochs=1),
)
TRAIN_PRESETS = MappingProxyType({"full": TrainConfig(), "debug": DEBUG_TRAIN, "chat": CHAT_TRAIN,
                                  "chat-debug": CHAT_DEBUG, "honest": HONEST_TRAIN})


def with_overrides(cfg: TrainConfig, *, total_steps: int | None = None, anneal_start: int | None = None,
                   micro_tokens: int | None = None, time_budget_hours: float | None = None,
                   mix: tuple[ChatData, ...] | None = None,
                   compute: tuple[PhaseCompute, ...] | None = None) -> TrainConfig:
    """A copy of ``cfg`` with command-line overrides; ``anneal_start`` moves the last phase's start step, ``mix``
    replaces a chat run's datasets and ``compute`` its per-phase compute settings."""
    if cfg.chat is not None and (total_steps is not None or anneal_start is not None):
        raise ValueError("chat runs take their length from the data; --total-steps and --anneal-start do not apply")
    changes: dict = {}
    if total_steps is not None:
        changes["total_steps"] = total_steps
    if anneal_start is not None:
        changes["phases"] = (*cfg.phases[:-1], dataclasses.replace(cfg.phases[-1], start_step=anneal_start))
    if micro_tokens is not None:
        changes["micro_tokens"] = micro_tokens
    if time_budget_hours is not None:
        changes["time_budget_seconds"] = time_budget_hours * 3600
    if mix is not None:
        if cfg.chat is None:
            raise ValueError("--mix is only for chat fine-tuning (--preset chat or chat-debug)")
        changes["chat"] = dataclasses.replace(cfg.chat, mix=tuple(mix), data=())
    if compute is not None:
        changes["compute"] = tuple(compute)
    return dataclasses.replace(cfg, **changes)


FINISH_SHARE = 0.85  # the anneal is the last 15% of a run
FINISH_MAX_EXTRA = 10_000  # Finish early trains at most this many more steps


def finish_early(cfg: TrainConfig, step: int) -> TrainConfig:
    """'Finish early': end the run at ``step`` / 0.85 (at most 10,000 more steps, never past the planned end), with
    its last phase (long context, learning rate to zero) starting now; used with --init-from --init-mode full."""
    anneal = min(step, cfg.phases[-1].start_step)
    total = min(math.ceil(step / FINISH_SHARE), step + FINISH_MAX_EXTRA, cfg.total_steps)
    if total <= step or (total, anneal) == (cfg.total_steps, cfg.phases[-1].start_step):
        raise ValueError(f"step {step:,} is already on the way to the planned end; nothing to finish early")
    return with_overrides(cfg, total_steps=total, anneal_start=anneal)


def parse_mix(items: Sequence[str]) -> tuple[ChatData, ...]:
    """``--mix`` items: ``NAME=TIMES`` (required) or ``NAME=TIMES:optional`` (skipped when not attached)."""
    mix = []
    for item in items:
        name, sep, rest = item.partition("=")
        times, _, flag = rest.partition(":")
        if not sep or not name.strip() or not times.isdigit() or flag not in ("", "optional"):
            raise ValueError(f"--mix {item!r}: use NAME=TIMES or NAME=TIMES:optional, for example sft-qwen=2:optional")
        mix.append(ChatData(name.strip(), int(times), required=flag != "optional"))
    return tuple(mix)


def parse_compute(items: Sequence[str]) -> tuple[PhaseCompute, ...]:
    """``--compute`` items: ``PHASE=TOKENS`` (piece size) or ``PHASE=TOKENS:no-remat`` (also recompute off)."""
    settings = []
    for item in items:
        name, sep, rest = item.partition("=")
        tokens, _, flag = rest.partition(":")
        if not sep or not name.strip() or not tokens.isdigit() or flag not in ("", "no-remat"):
            raise ValueError(f"--compute {item!r}: use PHASE=TOKENS or PHASE=TOKENS:no-remat, for example "
                             "main=131072:no-remat")
        settings.append(PhaseCompute(name.strip(), int(tokens), remat=flag != "no-remat"))
    return tuple(settings)
