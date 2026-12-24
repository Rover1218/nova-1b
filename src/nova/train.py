"""Sharded training mechanics: FSDP over one 'data' mesh axis, gradient accumulation, evaluation, health."""
from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from nova.config import ModelConfig, TrainConfig, compute_for, compute_layout, micro_layout, phase_at
from nova.data import Batch, MixtureSampler, Source, TrainData, group_of, val_windows
from nova.loss import loss_sums
from nova.model import forward, init_params
from nova.schedule import learning_rate

MIN_HISTORY = 20  # losses needed before the spike check starts

TrainStep = Callable[[dict, Batch], tuple[dict, dict]]
EvalStep = Callable[[dict, Batch], tuple[jax.Array, jax.Array]]


def make_mesh(devices: Sequence[jax.Device] | None = None) -> Mesh:
    """A 1-D mesh named 'data' over ``devices`` (default: every device on this host)."""
    return Mesh(np.array(jax.devices() if devices is None else list(devices)), ("data",))


def shard_spec(shape: Sequence[int], n_devices: int) -> P:
    """FSDP rule: shard the largest dimension divisible by the device count; replicate scalars and vectors."""
    dims = [i for i, size in enumerate(shape) if size % n_devices == 0]
    if len(shape) < 2 or not dims:
        return P()
    axis = max(dims, key=lambda i: shape[i])
    return P(*("data" if i == axis else None for i in range(len(shape))))


def decay_mask(params: dict) -> dict:
    """Weight decay applies to weight matrices and the embedding, never to RMSNorm scales."""
    return jax.tree_util.tree_map_with_path(lambda path, _: not str(path[-1].key).endswith("norm"), params)


def make_optimizer(cfg: TrainConfig) -> optax.GradientTransformation:
    return optax.chain(
        optax.clip_by_global_norm(cfg.clip_norm),
        optax.adamw(lambda count: learning_rate(cfg, count), b1=cfg.beta1, b2=cfg.beta2, eps=cfg.eps,
                    weight_decay=cfg.weight_decay, mask=decay_mask),
    )


def _fresh_state(model_cfg: ModelConfig, train_cfg: TrainConfig) -> Callable[[jax.Array], dict]:
    tx = make_optimizer(train_cfg)

    def fresh(key: jax.Array) -> dict:
        params = init_params(model_cfg, key)
        return {"params": params, "opt": tx.init(params), "step": jnp.zeros((), jnp.int32)}

    return fresh


def state_shardings(model_cfg: ModelConfig, train_cfg: TrainConfig, mesh: Mesh) -> dict:
    abstract = jax.eval_shape(_fresh_state(model_cfg, train_cfg), jax.random.key(0))
    return jax.tree.map(lambda x: NamedSharding(mesh, shard_spec(x.shape, mesh.size)), abstract)


def abstract_state(model_cfg: ModelConfig, train_cfg: TrainConfig, mesh: Mesh) -> dict:
    """Shapes, dtypes and shardings of the training state, without allocating it (restore target)."""
    abstract = jax.eval_shape(_fresh_state(model_cfg, train_cfg), jax.random.key(0))
    return jax.tree.map(lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s),
                        abstract, state_shardings(model_cfg, train_cfg, mesh))


def init_state(model_cfg: ModelConfig, train_cfg: TrainConfig, mesh: Mesh) -> dict:
    """A fresh sharded state; each device creates only its own slice."""
    fresh = jax.jit(_fresh_state(model_cfg, train_cfg), out_shardings=state_shardings(model_cfg, train_cfg, mesh))
    return fresh(jax.random.key(train_cfg.seed))


def state_from_params(model_cfg: ModelConfig, train_cfg: TrainConfig, mesh: Mesh, params: dict) -> dict:
    """A training state at step 0 with a fresh optimizer around existing parameters (fine-tuning)."""
    tx = make_optimizer(train_cfg)
    start = jax.jit(lambda p: {"params": p, "opt": tx.init(p), "step": jnp.zeros((), jnp.int32)},
                    out_shardings=state_shardings(model_cfg, train_cfg, mesh))
    return start(params)


def _by_batch(mesh: Mesh) -> Callable[[jax.Array], jax.Array]:
    sharding = NamedSharding(mesh, P("data", None, None))
    return lambda x: jax.lax.with_sharding_constraint(x, sharding)


def make_train_step(model_cfg: ModelConfig, train_cfg: TrainConfig, mesh: Mesh, remat: bool = True) -> TrainStep:
    """jit-compiled step over a [n_pieces, rows, seq] batch; the input state is donated (do not reuse it).

    ``remat`` recomputes each layer in the backward pass instead of keeping its activations (less memory, about a
    third more work).
    """
    tx = make_optimizer(train_cfg)
    constrain = _by_batch(mesh)

    def micro_loss(params: dict, inputs: jax.Array, targets: jax.Array, mask: jax.Array,
                   denom: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        hidden = forward(params, inputs, model_cfg, remat=remat, constrain=constrain)
        ce, z = loss_sums(params, hidden, targets, mask, train_cfg.loss_chunk)
        return (ce + train_cfg.z_loss * z) / denom, (ce / denom, z / denom)

    grad_fn = jax.value_and_grad(micro_loss, has_aux=True)

    def step(state: dict, batch: Batch) -> tuple[dict, dict]:
        params = state["params"]
        denom = jnp.maximum(jnp.sum(batch.loss_mask), 1.0)

        def accumulate(carry: tuple, micro: tuple) -> tuple[tuple, None]:
            grads, ce, z = carry
            (_, (ce_i, z_i)), g = grad_fn(params, *micro, denom)
            return (jax.tree.map(jnp.add, grads, g), ce + ce_i, z + z_i), None

        zero = jnp.zeros((), jnp.float32)
        (grads, ce, z), _ = jax.lax.scan(accumulate, (jax.tree.map(jnp.zeros_like, params), zero, zero),
                                         tuple(batch))
        updates, opt = tx.update(grads, state["opt"], params)
        new_state = {"params": optax.apply_updates(params, updates), "opt": opt, "step": state["step"] + 1}
        metrics = {"loss": ce, "z_loss": z, "grad_norm": optax.tree.norm(grads),
                   "lr": learning_rate(train_cfg, state["step"])}
        return new_state, metrics

    shardings = state_shardings(model_cfg, train_cfg, mesh)
    return jax.jit(step, in_shardings=(shardings, NamedSharding(mesh, P(None, "data", None))),
                   out_shardings=(shardings, None), donate_argnums=0)


def train_steps(model_cfg: ModelConfig, train_cfg: TrainConfig, mesh: Mesh) -> dict[str, TrainStep]:
    """The train step of each phase, by name: one per recompute setting, so phases that share it share compiles."""
    by_remat: dict[bool, TrainStep] = {}
    for phase in train_cfg.phases:
        remat = compute_for(train_cfg, phase).remat
        if remat not in by_remat:
            by_remat[remat] = make_train_step(model_cfg, train_cfg, mesh, remat=remat)
    return {phase.name: by_remat[compute_for(train_cfg, phase).remat] for phase in train_cfg.phases}


def regroup(batch: Batch, n_pieces: int, rows: int) -> Batch:
    """Join consecutive drawn micro-batches [n_draw, rows_draw, seq] into [n_pieces, rows, seq], keeping row order."""
    n_draw, rows_draw, seq = batch.inputs.shape
    if n_draw * rows_draw != n_pieces * rows:
        raise ValueError(f"{n_draw} x {rows_draw} drawn sequences cannot form {n_pieces} pieces of {rows}")
    return Batch(*(a.reshape(n_pieces, rows, seq) for a in batch))


def train_batch(data: TrainData, cfg: TrainConfig, step: int, n_devices: int) -> Batch:
    """The step's batch, drawn exactly as before (micro_layout) and shaped for the TPU (compute_layout). NumPy only."""
    phase = phase_at(cfg, step)
    drawn = data.step_batch(phase, step, *micro_layout(cfg, phase, n_devices))
    return regroup(drawn, *compute_layout(cfg, phase, n_devices))


def make_eval_step(model_cfg: ModelConfig, train_cfg: TrainConfig, mesh: Mesh) -> EvalStep:
    """jit-compiled (masked cross-entropy sum, masked token count) for a [rows, seq] batch."""
    constrain = _by_batch(mesh)

    def evaluate(params: dict, batch: Batch) -> tuple[jax.Array, jax.Array]:
        hidden = forward(params, batch.inputs, model_cfg, remat=False, constrain=constrain)
        ce, _ = loss_sums(params, hidden, batch.targets, batch.loss_mask, train_cfg.loss_chunk)
        return ce, jnp.sum(batch.loss_mask)

    param_shardings = state_shardings(model_cfg, train_cfg, mesh)["params"]
    return jax.jit(evaluate, in_shardings=(param_shardings, NamedSharding(mesh, P("data", None))))


def padded_chunks(batch: Batch, rows: int) -> list[Batch]:
    """Split a [n, seq] batch into [rows, seq] pieces, padding the last with zero-mask rows."""
    n = batch.inputs.shape[0]
    total = -(-n // rows) * rows
    padded = Batch(*(np.concatenate([a, np.zeros((total - n, *a.shape[1:]), a.dtype)]) for a in batch))
    return [Batch(*(a[i:i + rows] for a in padded)) for i in range(0, total, rows)]


def batch_losses(eval_step: EvalStep, params: dict, batches: Mapping[str, Batch], rows: int) -> dict:
    """Mean masked cross-entropy per source and per group over fixed batches (a batch with no masked token is
    skipped)."""
    sums: dict[str, tuple[float, float]] = {}
    for key, batch in batches.items():
        results = [eval_step(params, chunk) for chunk in padded_chunks(batch, rows)]
        ce, n = sum(float(c) for c, _ in results), sum(float(m) for _, m in results)
        if n > 0:
            sums[key] = (ce, n)
    groups: dict[str, tuple[float, float]] = {}
    for key, (ce, n) in sums.items():
        group_ce, group_n = groups.get(group_of(key), (0.0, 0.0))
        groups[group_of(key)] = (group_ce + ce, group_n + n)
    return {"sources": {k: ce / n for k, (ce, n) in sums.items()},
            "groups": {g: ce / n for g, (ce, n) in groups.items()}}


def validation_losses(eval_step: EvalStep, params: dict, sources: Mapping[str, Source], seq_len: int,
                      windows: int, rows: int) -> dict:
    """Mean validation cross-entropy per source and per group (sources without val.bin are skipped)."""
    batches = {key: batch for key, source in sources.items()
               if (batch := val_windows(source, seq_len, windows)) is not None}
    return batch_losses(eval_step, params, batches, rows)


def check_health(loss: float, grad_norm: float, recent: Sequence[float], spike_factor: float) -> str | None:
    """'nan' for a non-finite loss or gradient, 'spike' for a loss far above the recent median, else None."""
    if not (math.isfinite(loss) and math.isfinite(grad_norm)):
        return "nan"
    if len(recent) >= MIN_HISTORY and loss > spike_factor * statistics.median(recent):
        return "spike"
    return None


def mfu(model_cfg: ModelConfig, train_cfg: TrainConfig, seq_len: int, tokens_per_s: float, n_devices: int) -> float:
    """Model FLOPs utilisation: achieved training FLOP/s over the devices' bf16 peak."""
    return tokens_per_s * model_cfg.flops_per_token(seq_len) / (train_cfg.peak_flops_per_device * n_devices)


def benchmark(model_cfg: ModelConfig, train_cfg: TrainConfig, sources: Mapping[str, Source], phase_name: str,
              steps: int, clock: Callable[[], float] = time.perf_counter) -> dict:
    """Speed and memory of ``steps`` training steps at one phase's shape (after one compile step)."""
    phase = next((p for p in train_cfg.phases if p.name == phase_name), None)
    if phase is None:
        raise ValueError(f"unknown phase {phase_name!r}; phases: {[p.name for p in train_cfg.phases]}")
    mesh = make_mesh()
    n_pieces, rows = compute_layout(train_cfg, phase, mesh.size)
    sampler = MixtureSampler(sources, train_cfg.seed, model_cfg.vocab_size)
    train_step = train_steps(model_cfg, train_cfg, mesh)[phase.name]
    first = phase.start_step  # the phase's own steps, so the batches have its shape
    state = init_state(model_cfg, train_cfg, mesh)
    state, metrics = train_step(state, train_batch(sampler, train_cfg, first, mesh.size))
    float(metrics["loss"])
    started = clock()
    for i in range(1, steps + 1):
        state, metrics = train_step(state, train_batch(sampler, train_cfg, first + i, mesh.size))
    loss = float(metrics["loss"])
    seconds = clock() - started
    tokens_per_s = steps * phase.batch_seqs * phase.seq_len / seconds
    stats = [d.memory_stats() or {} for d in jax.devices()]
    peak = max((s.get("peak_bytes_in_use", 0) for s in stats), default=0)
    return {"phase": phase.name, "seq_len": phase.seq_len, "micro_batches": n_pieces, "micro_rows": rows,
            "remat": compute_for(train_cfg, phase).remat,
            "seconds_per_step": seconds / steps, "tokens_per_s": tokens_per_s, "loss": loss,
            "mfu": mfu(model_cfg, train_cfg, phase.seq_len, tokens_per_s, mesh.size),
            "peak_memory_gb": peak / 2**30}
