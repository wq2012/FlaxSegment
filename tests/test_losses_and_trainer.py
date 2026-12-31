"""Loss functions, PIT invariance, encoder freezing, sharded dataset, and CPU smoke training."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flaxsegment.configs import SUPPORTED_LOSS_MODES, preset_config
from flaxsegment.export import export_to_onnx
from flaxsegment.losses import (
    compute_flaxsegment_loss,
    compute_powerset_loss,
    make_cosine_warmup_schedule,
)
from flaxsegment.models import build_flax_model
from flaxsegment.onnx_runtime import ONNXSegmenter
from flaxsegment.powerset import POWERSET_PERMUTATION_TABLE
from flaxsegment.trainer import (
    ShardedPowersetDataset,
    SyntheticPowersetDataset,
    create_train_state,
    load_checkpoint_params,
    make_multi_step_train_fn,
    run_training_loop,
)


@pytest.mark.parametrize("loss_mode", SUPPORTED_LOSS_MODES)
@pytest.mark.parametrize("pit", [False, True])
def test_all_loss_modes_and_gradients_finite(loss_mode: str, pit: bool) -> None:
    cfg = preset_config("fbank_conformer_small")
    cfg.loss.mode = loss_mode
    cfg.loss.pit_powerset = pit

    model = build_flax_model(cfg)
    ds = SyntheticPowersetDataset(chunk_duration_sec=1.0, seed=0)
    batch = ds.sample_batch(2)

    params = model.init(
        jax.random.PRNGKey(0), jnp.asarray(batch["waveform"]), deterministic=False
    )["params"]

    def _loss(p):
        outs, _ = model.apply(
            {"params": p},
            jnp.asarray(batch["waveform"]),
            deterministic=False,
            rngs={"dropout": jax.random.PRNGKey(1)},
        )
        return compute_flaxsegment_loss(
            cfg,
            outs,
            jnp.asarray(batch["powerset_labels"]),
            valid_mask=jnp.asarray(batch["valid_mask"]),
        )

    (loss_val, metrics), grads = jax.value_and_grad(_loss, has_aux=True)(params)
    assert np.isfinite(float(loss_val))
    assert float(loss_val) > 0.0
    assert 0.0 <= float(metrics["powerset_acc"]) <= 1.0
    for leaf in jax.tree_util.tree_leaves(grads):
        assert np.all(np.isfinite(np.asarray(leaf)))


def test_cosine_warmup_schedule_short_and_full() -> None:
    for total_steps in (2, 8, 40000):
        sched = make_cosine_warmup_schedule(
            learning_rate=5e-4,
            min_learning_rate=1e-5,
            warmup_steps=2000,
            total_steps=total_steps,
        )
        assert float(sched(0)) == 0.0
        assert float(sched(total_steps)) > 0.0


def test_pit_powerset_exact_permutation_invariance() -> None:
    rng = np.random.default_rng(5)
    logits = rng.normal(0.0, 1.0, size=(3, 40, 7)).astype(np.float32)
    log_probs = jax.nn.log_softmax(jnp.asarray(logits), axis=-1)
    targets = jnp.asarray(rng.integers(0, 7, size=(3, 40), dtype=np.int32))

    base_pit = float(compute_powerset_loss(log_probs, targets, pit_powerset=True))
    for p_idx in range(6):
        perm = jnp.asarray(POWERSET_PERMUTATION_TABLE[p_idx])
        perm_targets = perm[targets]
        p_loss = float(compute_powerset_loss(log_probs, perm_targets, pit_powerset=True))
        assert abs(p_loss - base_pit) < 1e-5


def test_whisper_freeze_encoder_zero_updates() -> None:
    cfg = preset_config("whisper_enc_powerset")
    cfg.model.freeze_encoder = True
    cfg.train.total_steps = 10
    cfg.train.warmup_steps = 1
    cfg.train.batch_size = 2

    state = create_train_state(cfg, jax.random.PRNGKey(0), sample_wav_len=6400)
    enc_before = jax.tree_util.tree_map(np.array, state.params["whisper_encoder"])
    head_before = jax.tree_util.tree_map(np.array, state.params["head"])

    ds = SyntheticPowersetDataset(chunk_duration_sec=0.4, seed=1)
    mb1 = ds.sample_batch(2)
    mb2 = ds.sample_batch(2)
    # Run 2 micro-steps so step 1 has non-zero post-warmup learning rate
    super_batch = {
        k: jnp.asarray(np.stack([mb1[k], mb2[k]], axis=0)) for k in mb1.keys()
    }
    step_fn = make_multi_step_train_fn(cfg, use_pmap=False)
    new_state, _ = step_fn(state, super_batch, jax.random.PRNGKey(2))

    for a, b in zip(
        jax.tree_util.tree_leaves(enc_before),
        jax.tree_util.tree_leaves(new_state.params["whisper_encoder"]),
    ):
        assert np.array_equal(a, np.asarray(b)), "Frozen whisper_encoder parameter changed!"

    head_changed = any(
        not np.allclose(a, np.asarray(b))
        for a, b in zip(
            jax.tree_util.tree_leaves(head_before),
            jax.tree_util.tree_leaves(new_state.params["head"]),
        )
    )
    assert head_changed, "Trainable head parameters did not update!"


def test_cpu_smoke_training_checkpoint_shard_and_export(tmp_path: Path) -> None:
    # 1. Create a real `.npz` powerset shard and test ShardedPowersetDataset
    synth = SyntheticPowersetDataset(chunk_duration_sec=1.0, seed=10)
    b_raw = synth.sample_batch(8)
    shard_path = tmp_path / "train_shard_0000.npz"
    np.savez(
        shard_path,
        audio_int16=np.clip(b_raw["waveform"] * 32767.0, -32768, 32767).astype(np.int16),
        powerset_labels=b_raw["powerset_labels"].astype(np.uint8),
        valid_mask=b_raw["valid_mask"].astype(np.uint8),
        license_tiers=np.array(["permissive"] * 8),
    )
    ds = ShardedPowersetDataset([shard_path], license_tier="permissive", seed=12, augment=True)
    assert len(ds) == 8

    # 2. Run a 6-step CPU smoke training loop using jax.lax.scan (steps_per_loop=2)
    cfg = preset_config("fbank_conformer_small")
    cfg.model.num_layers = 2
    cfg.model.d_model = 64
    cfg.model.head_hidden_dim = 64
    cfg.loss.mode = "powerset_ce_scd"
    cfg.train.total_steps = 6
    cfg.train.batch_size = 2
    cfg.train.steps_per_loop = 2
    cfg.train.warmup_steps = 2
    cfg.train.eval_every_steps = 6
    cfg.train.save_every_steps = 4
    cfg.train.log_every_steps = 2

    run_dir = tmp_path / "smoke_run"
    dev_batches = [synth.sample_batch(2)]
    res = run_training_loop(
        cfg,
        ds.sample_batch,
        run_dir,
        num_steps=6,
        steps_per_loop=2,
        dev_batches=dev_batches,
        log_every=2,
    )
    assert res.final_step == 6
    assert np.isfinite(res.final_metrics["loss"])
    assert res.dev_metrics is not None
    assert "powerset_acc" in res.dev_metrics
    assert "vad_f1" in res.dev_metrics
    assert "osd_f1" in res.dev_metrics
    assert "scd_f1_250ms" in res.dev_metrics
    assert (run_dir / "train_log.jsonl").exists()
    assert (run_dir / "eval_log.jsonl").exists()

    # 3. Reload saved EMA checkpoint and export to safetensors + ONNX + run segment_audio
    model = build_flax_model(cfg)
    template = model.init(
        jax.random.PRNGKey(0), jnp.zeros((1, 16000), dtype=jnp.float32), deterministic=True
    )["params"]
    restored_params, step = load_checkpoint_params(res.checkpoint_path, template, use_ema=True)
    assert step == 6

    export_dir = tmp_path / "exported_bundle"
    report = export_to_onnx(
        cfg, restored_params, export_dir, export_int8=True, backend="torch"
    )
    assert report.jax_vs_onnx_fp32_powerset_max_abs_diff is not None
    assert report.jax_vs_onnx_fp32_powerset_max_abs_diff < 1e-4

    ort_seg = ONNXSegmenter.from_pretrained(export_dir, quantized=False)
    seg_res = ort_seg.segment_audio(
        b_raw["waveform"][0], chunk_duration_sec=1.0, step_duration_sec=0.5
    )
    assert seg_res.vad_probs.shape[0] == 50
    assert seg_res.multilabel_probs.shape == (50, 3)
