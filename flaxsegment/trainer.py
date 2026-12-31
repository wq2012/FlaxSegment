"""Multi-step JAX/Flax training engine (`jit` and multi-chip TPU `pmap` + `jax.lax.scan`).

Features:
  - `jax.lax.scan` multi-step execution inside `pmap` / `jit` for high TPU duty cycle
  - AdamW + cosine warmup schedule + global norm gradient clipping + EMA parameters
  - Optional encoder freezing (`cfg.model.freeze_encoder=True` for `whisper_enc_powerset`)
  - Periodic validation reporting exact powerset accuracy, VAD F1, OSD F1, SCD F1@250ms
  - Safe msgpack checkpointing & resume + synthetic & sharded `.npz` dataset loaders
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from flax import serialization
from flax.training import train_state
import jax
import jax.numpy as jnp
import numpy as np
import optax

from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.losses import compute_flaxsegment_loss, make_cosine_warmup_schedule
from flaxsegment.metrics import evaluate_segmentation_batch
from flaxsegment.models import (
    build_flax_model,
    count_parameters,
    load_whisper_encoder_weights_into_flax,
)
from flaxsegment.powerset import multilabel_to_powerset


class FlaxSegmentTrainState(train_state.TrainState):
    """Flax TrainState extended with Exponential Moving Average (EMA) parameters."""

    ema_params: Any


def _build_optimizer(
    cfg: FlaxSegmentConfig, params: Any
) -> optax.GradientTransformation:
    schedule = make_cosine_warmup_schedule(
        learning_rate=cfg.train.learning_rate,
        min_learning_rate=cfg.train.min_learning_rate,
        warmup_steps=cfg.train.warmup_steps,
        total_steps=cfg.train.total_steps,
    )
    base_opt = optax.chain(
        optax.clip_by_global_norm(cfg.train.grad_clip_norm),
        optax.adamw(
            learning_rate=schedule,
            weight_decay=cfg.train.weight_decay,
        ),
    )
    if not (cfg.model.architecture == "whisper_enc_powerset" and cfg.model.freeze_encoder):
        return base_opt

    def _label_fn(path_keys, _leaf):
        for k in path_keys:
            if str(getattr(k, "key", k)) == "whisper_encoder":
                return "freeze"
        return "train"

    labels = jax.tree_util.tree_map_with_path(_label_fn, params)
    return optax.multi_transform(
        {"train": base_opt, "freeze": optax.set_to_zero()}, labels
    )


def create_train_state(
    cfg: FlaxSegmentConfig,
    rng: jax.Array,
    *,
    sample_wav_len: Optional[int] = None,
    whisper_weights_path: Optional[Union[str, Path]] = None,
) -> FlaxSegmentTrainState:
    """Initialize FlaxSegment parameters, optional pretrained Whisper encoder, EMA, and AdamW."""
    model = build_flax_model(cfg)
    init_rng, drop_rng = jax.random.split(rng)
    wav_len = int(sample_wav_len or cfg.audio.chunk_samples)
    dummy_wav = jnp.zeros((1, wav_len), dtype=jnp.float32)

    variables = model.init(
        {"params": init_rng, "dropout": drop_rng},
        dummy_wav,
        deterministic=False,
    )
    params = variables["params"]

    if cfg.model.architecture == "whisper_enc_powerset" and whisper_weights_path is not None:
        params, _ = load_whisper_encoder_weights_into_flax(params, whisper_weights_path)

    tx = _build_optimizer(cfg, params)
    return FlaxSegmentTrainState.create(
        apply_fn=model.apply,
        params=params,
        ema_params=jax.tree_util.tree_map(jnp.copy, params),
        tx=tx,
    )


def make_multi_step_train_fn(
    cfg: FlaxSegmentConfig,
    *,
    use_pmap: bool = False,
) -> Callable[
    [FlaxSegmentTrainState, Dict[str, jnp.ndarray], jax.Array],
    Tuple[FlaxSegmentTrainState, Dict[str, jnp.ndarray]],
]:
    """Create compiled multi-step (`jax.lax.scan`) single-device or `pmap` train step.

    Expects `super_batch` leaves of shape:
      - `use_pmap=False`: `(steps_per_loop, batch_size, ...)`
      - `use_pmap=True`:  `(n_devices, steps_per_loop, per_dev_batch, ...)`
    """
    ema_decay = float(cfg.train.ema_decay)

    def _single_micro_step(
        carry: Tuple[FlaxSegmentTrainState, jax.Array],
        batch: Dict[str, jnp.ndarray],
    ) -> Tuple[Tuple[FlaxSegmentTrainState, jax.Array], Dict[str, jnp.ndarray]]:
        state, rng = carry
        next_rng, drop_rng = jax.random.split(rng)

        def loss_fn(params):
            outputs, _ = state.apply_fn(
                {"params": params},
                batch["waveform"],
                deterministic=False,
                rngs={"dropout": drop_rng},
            )
            return compute_flaxsegment_loss(
                cfg,
                outputs,
                batch["powerset_labels"],
                valid_mask=batch.get("valid_mask"),
                scd_targets=batch.get("scd_targets"),
            )

        (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        if use_pmap:
            grads = jax.lax.pmean(grads, axis_name="devices")
            metrics = jax.lax.pmean(metrics, axis_name="devices")

        new_state = state.apply_gradients(grads=grads)
        new_ema = jax.tree_util.tree_map(
            lambda e, p: ema_decay * e + (1.0 - ema_decay) * p,
            state.ema_params,
            new_state.params,
        )
        new_state = new_state.replace(ema_params=new_ema)
        return (new_state, next_rng), metrics

    def _scan_steps(
        state: FlaxSegmentTrainState,
        super_batch: Dict[str, jnp.ndarray],
        rng: jax.Array,
    ) -> Tuple[FlaxSegmentTrainState, Dict[str, jnp.ndarray]]:
        (new_state, _), stacked_metrics = jax.lax.scan(
            _single_micro_step, (state, rng), super_batch
        )
        mean_metrics = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), stacked_metrics)
        return new_state, mean_metrics

    if use_pmap:
        return jax.pmap(_scan_steps, axis_name="devices")
    return jax.jit(_scan_steps)


def save_checkpoint(
    output_dir: Union[str, Path],
    cfg: FlaxSegmentConfig,
    state: FlaxSegmentTrainState,
    *,
    step: Optional[int] = None,
    replicated: bool = False,
    suffix: str = "",
) -> Path:
    """Persist config, raw params, and EMA params to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save_yaml(out / "config.yml")
    cfg.save_json(out / "config.json")

    params_host = jax.device_get(
        jax.tree_util.tree_map(lambda x: x[0], state.params) if replicated else state.params
    )
    ema_host = jax.device_get(
        jax.tree_util.tree_map(lambda x: x[0], state.ema_params)
        if replicated
        else state.ema_params
    )
    step_val = int(
        step if step is not None else (state.step[0] if replicated else state.step)
    )

    ckpt_path = out / f"flax_model{suffix}.msgpack"
    payload = {"step": step_val, "params": params_host, "ema_params": ema_host}
    ckpt_path.write_bytes(serialization.to_bytes(payload))
    (out / "checkpoint_meta.json").write_text(
        json.dumps(
            {
                "step": step_val,
                "num_params": count_parameters(params_host),
                "name": cfg.name,
                "architecture": cfg.model.architecture,
                "causal": cfg.model.causal,
                "loss_mode": cfg.loss.mode,
                "license_tier": cfg.data.license_tier,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return ckpt_path


def load_checkpoint_params(
    ckpt_path: Union[str, Path],
    template_params: Any,
    *,
    use_ema: bool = True,
) -> Tuple[Any, int]:
    """Restore Flax parameters (EMA or raw) from a saved `flax_model*.msgpack`."""
    raw_bytes = Path(ckpt_path).read_bytes()
    template = {"step": 0, "params": template_params, "ema_params": template_params}
    restored = serialization.from_bytes(template, raw_bytes)
    params = restored["ema_params"] if use_ema else restored["params"]
    return params, int(restored["step"])


def evaluate_on_batches(
    cfg: FlaxSegmentConfig,
    params: Any,
    batches: Sequence[Dict[str, np.ndarray]],
) -> Dict[str, float]:
    """Evaluate a Flax checkpoint over held-out dev batches reporting exact segmentation metrics."""
    model = build_flax_model(cfg)

    @jax.jit
    def _infer(wav: jnp.ndarray):
        outs, _ = model.apply({"params": params}, wav, deterministic=True)
        return outs["powerset_log_probs"], outs["scd_logits"]

    all_ps: List[np.ndarray] = []
    all_scd: List[np.ndarray] = []
    all_tgts: List[np.ndarray] = []
    all_masks: List[np.ndarray] = []
    for batch in batches:
        ps_j, scd_j = _infer(jnp.asarray(batch["waveform"]))
        all_ps.append(np.asarray(ps_j, dtype=np.float32))
        all_scd.append(np.asarray(scd_j, dtype=np.float32))
        all_tgts.append(np.asarray(batch["powerset_labels"], dtype=np.int32))
        if "valid_mask" in batch:
            all_masks.append(np.asarray(batch["valid_mask"], dtype=np.float32))
        else:
            all_masks.append(np.ones_like(batch["powerset_labels"], dtype=np.float32))

    return evaluate_segmentation_batch(
        np.concatenate(all_ps, axis=0),
        np.concatenate(all_scd, axis=0),
        np.concatenate(all_tgts, axis=0),
        valid_mask=np.concatenate(all_masks, axis=0),
        frame_duration_sec=cfg.audio.frame_duration_sec,
    )


class SyntheticPowersetDataset:
    """Deterministic synthetic multi-speaker audio generator for CPU smoke tests."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        chunk_duration_sec: float = 2.0,
        seed: int = 0,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_samples = int(round(sample_rate * chunk_duration_sec))
        self.chunk_samples = (self.chunk_samples // 320) * 320
        self.chunk_frames = self.chunk_samples // 320
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int) -> Dict[str, np.ndarray]:
        t = np.arange(self.chunk_samples, dtype=np.float32) / float(self.sample_rate)
        wavs = np.zeros((batch_size, self.chunk_samples), dtype=np.float32)
        labels = np.zeros((batch_size, self.chunk_frames), dtype=np.int32)
        masks = np.ones((batch_size, self.chunk_frames), dtype=np.float32)

        for b in range(batch_size):
            ml = np.zeros((self.chunk_frames, 3), dtype=np.float32)
            sig = self.rng.normal(0.0, 0.005, size=self.chunk_samples).astype(np.float32)
            n_spks = int(self.rng.integers(1, 4))
            freqs = [160.0, 290.0, 440.0]
            for s_idx in range(n_spks):
                f0 = freqs[s_idx] + float(self.rng.uniform(-20.0, 20.0))
                start_f = int(self.rng.integers(0, max(1, self.chunk_frames // 2)))
                dur_f = int(
                    self.rng.integers(
                        max(5, self.chunk_frames // 5),
                        max(6, self.chunk_frames - start_f),
                    )
                )
                end_f = min(self.chunk_frames, start_f + dur_f)
                ml[start_f:end_f, s_idx] = 1.0
                s0, s1 = start_f * 320, end_f * 320
                tone = (
                    0.2 * np.sin(2.0 * np.pi * f0 * t[s0:s1])
                    + 0.1 * np.sin(4.0 * np.pi * f0 * t[s0:s1])
                )
                sig[s0:s1] += tone.astype(np.float32)
            wavs[b] = np.clip(sig, -1.0, 1.0)
            labels[b] = multilabel_to_powerset(ml)

        return {
            "waveform": wavs,
            "powerset_labels": labels,
            "valid_mask": masks,
        }


class ShardedPowersetDataset:
    """In-memory loader for local `.npz` powerset segmentation shards."""

    def __init__(
        self,
        shard_paths: Sequence[Union[str, Path]],
        *,
        license_tier: str = "permissive",
        seed: int = 42,
        augment: bool = True,
        augment_gain_db: float = 6.0,
        augment_noise_prob: float = 0.3,
        augment_noise_std_max: float = 0.015,
        augment_polarity_prob: float = 0.5,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.augment = augment
        self.augment_gain_db = augment_gain_db
        self.augment_noise_prob = augment_noise_prob
        self.augment_noise_std_max = augment_noise_std_max
        self.augment_polarity_prob = augment_polarity_prob

        self._wavs: List[np.ndarray] = []
        self._labels: List[np.ndarray] = []
        self._masks: List[np.ndarray] = []
        self._index: List[Tuple[int, int]] = []

        for s_idx, spath in enumerate(shard_paths):
            with np.load(spath, allow_pickle=False) as data:
                wav_key = next(
                    k
                    for k in ("audio_int16", "waveforms_int16", "waveforms", "waveform")
                    if k in data.files
                )
                lbl_key = next(
                    k
                    for k in ("powerset_labels", "labels", "targets")
                    if k in data.files
                )
                wav_arr = np.array(data[wav_key], copy=True)
                lbl_arr = np.array(data[lbl_key], dtype=np.int32, copy=True)
                if "valid_mask" in data.files:
                    msk_arr = np.array(data["valid_mask"], dtype=np.float32, copy=True)
                else:
                    msk_arr = np.ones_like(lbl_arr, dtype=np.float32)

                tier_key = next(
                    (k for k in ("license_tiers", "tiers", "license_tier") if k in data.files),
                    None,
                )
                tiers = data[tier_key] if tier_key is not None else None

            self._wavs.append(wav_arr)
            self._labels.append(lbl_arr)
            self._masks.append(msk_arr)
            for item_idx in range(len(lbl_arr)):
                if tiers is not None and license_tier == "permissive":
                    t_str = str(tiers[item_idx]).lower()
                    allowed = {
                        "permissive",
                        "cc0",
                        "cc-by-4.0",
                        "apache-2.0",
                        "mit",
                        "public_domain",
                    }
                    if t_str not in allowed:
                        continue
                self._index.append((s_idx, item_idx))

        if not self._index:
            raise ValueError("ShardedPowersetDataset loaded 0 examples.")

    def __len__(self) -> int:
        return len(self._index)

    def _get_item(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_idx, i_idx = self._index[idx]
        w = self._wavs[s_idx][i_idx]
        if w.dtype == np.int16:
            wav = w.astype(np.float32) / 32768.0
        else:
            wav = w.astype(np.float32, copy=True)
        lbl = self._labels[s_idx][i_idx]
        msk = self._masks[s_idx][i_idx]

        if self.augment:
            if self.augment_gain_db > 0.0:
                gain_db = float(self.rng.uniform(-self.augment_gain_db, self.augment_gain_db))
                wav = wav * (10.0 ** (gain_db / 20.0))
            if self.rng.random() < self.augment_polarity_prob:
                wav = -wav
            if self.rng.random() < self.augment_noise_prob:
                std = float(self.rng.uniform(0.001, self.augment_noise_std_max))
                wav = wav + self.rng.normal(0.0, std, size=wav.shape).astype(np.float32)
            wav = np.clip(wav, -1.0, 1.0)
        return wav, lbl, msk

    def sample_batch(self, batch_size: int) -> Dict[str, np.ndarray]:
        idxs = self.rng.integers(0, len(self._index), size=batch_size)
        ws, ls, ms = zip(*(self._get_item(int(i)) for i in idxs))
        return {
            "waveform": np.stack(ws, axis=0),
            "powerset_labels": np.stack(ls, axis=0),
            "valid_mask": np.stack(ms, axis=0),
        }


@dataclass
class TrainRunResult:
    """Verified summary returned after a completed training run."""

    final_step: int
    num_params: int
    final_metrics: Dict[str, float]
    dev_metrics: Optional[Dict[str, float]]
    wall_time_sec: float
    checkpoint_path: str


def run_training_loop(
    cfg: FlaxSegmentConfig,
    batch_fn: Callable[[int], Dict[str, np.ndarray]],
    output_dir: Union[str, Path],
    *,
    num_steps: Optional[int] = None,
    steps_per_loop: Optional[int] = None,
    dev_batches: Optional[Sequence[Dict[str, np.ndarray]]] = None,
    whisper_weights_path: Optional[Union[str, Path]] = None,
    log_every: Optional[int] = None,
) -> TrainRunResult:
    """Run single-device or multi-chip `pmap` training with `jax.lax.scan` multi-step loop."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    total_steps = int(num_steps if num_steps is not None else cfg.train.total_steps)
    k_loop = max(1, int(steps_per_loop if steps_per_loop is not None else cfg.train.steps_per_loop))
    log_int = int(log_every if log_every is not None else cfg.train.log_every_steps)

    devices = jax.local_devices()
    n_dev = len(devices)
    use_pmap = n_dev > 1 and (cfg.train.batch_size % n_dev == 0)

    sample = batch_fn(min(2, cfg.train.batch_size))
    wav_len = int(sample["waveform"].shape[1])

    rng = jax.random.PRNGKey(cfg.train.seed)
    state = create_train_state(
        cfg,
        rng,
        sample_wav_len=wav_len,
        whisper_weights_path=whisper_weights_path,
    )
    num_params = count_parameters(state.params)

    if use_pmap:
        state = jax.device_put_replicated(state, devices)

    step_fn = make_multi_step_train_fn(cfg, use_pmap=use_pmap)
    log_file = out / "train_log.jsonl"
    eval_file = out / "eval_log.jsonl"
    t0 = time.monotonic()

    cur_step = 0
    last_metrics: Dict[str, float] = {}
    last_dev: Optional[Dict[str, float]] = None

    while cur_step < total_steps:
        chunk_k = min(k_loop, total_steps - cur_step)
        rng, step_rng = jax.random.split(rng)
        micro_batches = [batch_fn(cfg.train.batch_size) for _ in range(chunk_k)]
        stacked = {
            k: np.stack([mb[k] for mb in micro_batches], axis=0)
            for k in micro_batches[0].keys()
        }

        if use_pmap:
            per_dev = cfg.train.batch_size // n_dev
            j_batch = {
                k: jnp.asarray(v)
                .reshape((chunk_k, n_dev, per_dev) + v.shape[2:])
                .swapaxes(0, 1)
                for k, v in stacked.items()
            }
            step_rngs = jax.random.split(step_rng, n_dev)
            state, metrics = step_fn(state, j_batch, step_rngs)
            last_metrics = {k: float(v[0]) for k, v in metrics.items()}
        else:
            j_batch = {k: jnp.asarray(v) for k, v in stacked.items()}
            state, metrics = step_fn(state, j_batch, step_rng)
            last_metrics = {k: float(v) for k, v in metrics.items()}

        cur_step += chunk_k
        if cur_step == chunk_k or cur_step % max(1, log_int) < chunk_k or cur_step == total_steps:
            rec = {
                "step": cur_step,
                "elapsed_sec": round(time.monotonic() - t0, 3),
                **{k: round(v, 6) for k, v in last_metrics.items()},
            }
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        if (
            dev_batches is not None
            and cfg.train.eval_every_steps > 0
            and (cur_step % cfg.train.eval_every_steps < chunk_k or cur_step == total_steps)
        ):
            ema_host = jax.device_get(
                jax.tree_util.tree_map(lambda x: x[0], state.ema_params)
                if use_pmap
                else state.ema_params
            )
            last_dev = evaluate_on_batches(cfg, ema_host, dev_batches)
            ev_rec = {
                "step": cur_step,
                "elapsed_sec": round(time.monotonic() - t0, 3),
                **{k: round(v, 6) for k, v in last_dev.items()},
            }
            with open(eval_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev_rec) + "\n")

        if (
            cfg.train.save_every_steps > 0
            and cur_step % cfg.train.save_every_steps < chunk_k
            and cur_step < total_steps
        ):
            save_checkpoint(out, cfg, state, step=cur_step, replicated=use_pmap)

    ckpt_path = save_checkpoint(out, cfg, state, step=cur_step, replicated=use_pmap)
    return TrainRunResult(
        final_step=cur_step,
        num_params=num_params,
        final_metrics=last_metrics,
        dev_metrics=last_dev,
        wall_time_sec=time.monotonic() - t0,
        checkpoint_path=str(ckpt_path),
    )
