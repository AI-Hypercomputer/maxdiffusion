"""Copyright 2026 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

     https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import functools
import tempfile
import types

from absl.testing import absltest
from flax import linen as nn
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np
import optax
import orbax.checkpoint as ocp

from maxdiffusion import max_utils
from maxdiffusion.checkpointing import checkpointing_utils


class _DummyPartitionedUNet(nn.Module):
  """Minimal Linen module with LogicallyPartitioned parameters."""

  out_dim: int = 8

  def init_weights(self, rng, eval_only=False):
    init_fn = functools.partial(self.init, rng, jnp.ones((2, 4), dtype=jnp.float32))
    return jax.eval_shape(init_fn)["params"] if eval_only else init_fn()["params"]

  @nn.compact
  def __call__(self, x):
    kernel = self.param(
        "kernel",
        nn.with_logical_partitioning(nn.initializers.ones, ("embed", "heads")),
        (4, self.out_dim),
    )
    bias = self.param("bias", nn.initializers.zeros, (self.out_dim,))
    return x @ kernel + bias


def _make_test_config(checkpoint_dir: str, single_replica: bool = False):
  return types.SimpleNamespace(
      checkpoint_dir=checkpoint_dir,
      logical_axis_rules=(("embed", "fsdp"), ("heads", "tensor")),
      mesh_axes=("data", "fsdp", "context", "tensor"),
      jit_initializers=True,
      enable_single_replica_ckpt_restoring=single_replica,
  )


def _make_test_mesh() -> Mesh:
  devices = jax.devices()
  if len(devices) >= 8 and len(devices) % 4 == 0:
    shape = (2, 2, 1, len(devices) // 4)
  elif len(devices) >= 2 and len(devices) % 2 == 0:
    shape = (2, len(devices) // 2, 1, 1)
  else:
    shape = (1, 1, 1, 1)
  return Mesh(np.array(devices).reshape(shape), ("data", "fsdp", "context", "tensor"))


class CheckpointingUtilsTest(absltest.TestCase):
  """Tests Orbax checkpoint save/restore with LogicallyPartitioned states."""

  def test_setup_initial_state_restores_logically_partitioned_state(self):
    mesh = _make_test_mesh()
    model = _DummyPartitionedUNet()
    weights_init_fn = functools.partial(model.init_weights, rng=jax.random.PRNGKey(0))
    tx = optax.adamw(learning_rate=1e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
      config = _make_test_config(tmpdir, single_replica=False)
      with checkpointing_utils.create_orbax_checkpoint_manager(
          tmpdir,
          enable_checkpointing=True,
          save_interval_steps=1,
          checkpoint_type=checkpointing_utils.STABLE_DIFFUSION_CHECKPOINT,
          use_async=False,
      ) as mngr:
        state, shardings = max_utils.setup_initial_state(
            model=model,
            tx=tx,
            config=config,
            mesh=mesh,
            weights_init_fn=weights_init_fn,
            checkpoint_manager=mngr,
            checkpoint_item="unet_state",
            training=True,
        )
        self.assertEqual(int(state.step), 0)

        grads = jax.tree_util.tree_map(lambda p: jnp.full_like(p, 0.25), state.params)
        updated_state = state.apply_gradients(grads=grads)
        updated_state = updated_state.replace(step=jnp.array(7, dtype=jnp.int32))

        mngr.save(
            7,
            args=ocp.args.Composite(
                unet_state=ocp.args.PyTreeSave(updated_state),
                unet_config=ocp.args.JsonSave({"out_dim": 8}),
            ),
        )
        mngr.wait_until_finished()

        # Restore inside jax.set_mesh(mesh) to exercise global-mesh unboxing as well.
        with jax.set_mesh(mesh):
          restored_state, restored_shardings = max_utils.setup_initial_state(
              model=model,
              tx=tx,
              config=config,
              mesh=mesh,
              weights_init_fn=weights_init_fn,
              checkpoint_manager=mngr,
              checkpoint_item="unet_state",
              training=True,
          )

        self.assertEqual(int(restored_state.step), 7)
        np.testing.assert_allclose(
            np.asarray(restored_state.params["kernel"]),
            np.asarray(updated_state.params["kernel"]),
        )
        np.testing.assert_allclose(
            np.asarray(restored_state.params["bias"]),
            np.asarray(updated_state.params["bias"]),
        )
        self.assertEqual(
            restored_state.params["kernel"].sharding,
            NamedSharding(mesh, PartitionSpec("fsdp", "tensor")),
        )
        self.assertEqual(restored_shardings, shardings)

  def test_single_replica_restore_preserves_subsequent_checkpoint_saving(self):
    if jax.device_count() < 2:
      self.skipTest("Single-replica restore needs at least two devices to broadcast to.")
    mesh = _make_test_mesh()
    model = _DummyPartitionedUNet()
    weights_init_fn = functools.partial(model.init_weights, rng=jax.random.PRNGKey(42))
    tx = optax.adamw(learning_rate=1e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
      save_config = _make_test_config(tmpdir, single_replica=False)
      with checkpointing_utils.create_orbax_checkpoint_manager(
          tmpdir,
          enable_checkpointing=True,
          save_interval_steps=1,
          checkpoint_type=checkpointing_utils.STABLE_DIFFUSION_CHECKPOINT,
          use_async=False,
      ) as mngr:
        state, _ = max_utils.setup_initial_state(
            model=model,
            tx=tx,
            config=save_config,
            mesh=mesh,
            weights_init_fn=weights_init_fn,
            checkpoint_manager=mngr,
            checkpoint_item="unet_state",
            training=True,
        )
        saved_state = state.replace(
            step=jnp.array(5, dtype=jnp.int32),
            params={**state.params, "kernel": state.params["kernel"] * 3.5},
        )
        mngr.save(
            5,
            args=ocp.args.Composite(
                unet_state=ocp.args.PyTreeSave(saved_state),
                unet_config=ocp.args.JsonSave({"out_dim": 8}),
            ),
        )
        mngr.wait_until_finished()

        sr_config = _make_test_config(tmpdir, single_replica=True)
        restored_state, _ = max_utils.setup_initial_state(
            model=model,
            tx=tx,
            config=sr_config,
            mesh=mesh,
            weights_init_fn=weights_init_fn,
            checkpoint_manager=mngr,
            checkpoint_item="unet_state",
            training=True,
        )
        self.assertEqual(int(restored_state.step), 5)
        np.testing.assert_allclose(
            np.asarray(restored_state.params["kernel"]),
            np.asarray(saved_state.params["kernel"]),
        )

        # Saving a new checkpoint after single-replica restore must succeed (type handler restored).
        next_state = restored_state.replace(step=jnp.array(6, dtype=jnp.int32))
        mngr.save(
            6,
            args=ocp.args.Composite(
                unet_state=ocp.args.PyTreeSave(next_state),
                unet_config=ocp.args.JsonSave({"out_dim": 8}),
            ),
        )
        mngr.wait_until_finished()
        self.assertEqual(mngr.latest_step(), 6)

  def test_load_params_from_path_with_logically_partitioned_abstract_state(self):
    mesh = _make_test_mesh()
    model = _DummyPartitionedUNet()
    weights_init_fn = functools.partial(model.init_weights, rng=jax.random.PRNGKey(7))
    tx = optax.adamw(learning_rate=1e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
      config = _make_test_config(tmpdir, single_replica=False)
      with checkpointing_utils.create_orbax_checkpoint_manager(
          tmpdir,
          enable_checkpointing=True,
          save_interval_steps=1,
          checkpoint_type=checkpointing_utils.STABLE_DIFFUSION_CHECKPOINT,
          use_async=False,
      ) as mngr:
        state, _ = max_utils.setup_initial_state(
            model=model,
            tx=tx,
            config=config,
            mesh=mesh,
            weights_init_fn=weights_init_fn,
            checkpoint_manager=mngr,
            checkpoint_item="unet_state",
            training=True,
        )
        expected_kernel = state.params["kernel"] * 9.0
        state = state.replace(
            step=jnp.array(4, dtype=jnp.int32),
            params={**state.params, "kernel": expected_kernel},
        )
        mngr.save(
            4,
            args=ocp.args.Composite(
                unet_state=ocp.args.PyTreeSave(state),
                unet_config=ocp.args.JsonSave({"out_dim": 8}),
            ),
        )
        mngr.wait_until_finished()

        with jax.set_mesh(mesh):
          unboxed_abstract_state, _, _ = max_utils.get_abstract_state(
              model, None, config, mesh, weights_init_fn, training=False
          )
          restored_params = checkpointing_utils.load_params_from_path(
              config, mngr, unboxed_abstract_state.params, "unet_state"
          )

        np.testing.assert_allclose(np.asarray(restored_params["kernel"]), np.asarray(expected_kernel))

  def test_load_state_if_possible_raises_instead_of_silently_restarting_at_step_zero(self):
    mesh = _make_test_mesh()
    model_8 = _DummyPartitionedUNet(out_dim=8)
    weights_init_8 = functools.partial(model_8.init_weights, rng=jax.random.PRNGKey(0))
    tx = optax.adamw(learning_rate=1e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
      config = _make_test_config(tmpdir, single_replica=False)
      with checkpointing_utils.create_orbax_checkpoint_manager(
          tmpdir,
          enable_checkpointing=True,
          save_interval_steps=1,
          checkpoint_type=checkpointing_utils.STABLE_DIFFUSION_CHECKPOINT,
          use_async=False,
      ) as mngr:
        state, _ = max_utils.setup_initial_state(
            model=model_8,
            tx=tx,
            config=config,
            mesh=mesh,
            weights_init_fn=weights_init_8,
            checkpoint_manager=mngr,
            checkpoint_item="unet_state",
            training=True,
        )
        mngr.save(
            3,
            args=ocp.args.Composite(
                unet_state=ocp.args.PyTreeSave(state.replace(step=jnp.array(3, dtype=jnp.int32))),
                unet_config=ocp.args.JsonSave({"out_dim": 8}),
            ),
        )
        mngr.wait_until_finished()

        # Attempting to restore into a model with incompatible tree/shapes must raise
        # rather than silently returning None and resetting training to step 0.
        class _MismatchedModel(nn.Module):

          def init_weights(self, rng, eval_only=False):
            init_fn = functools.partial(self.init, rng, jnp.ones((2, 4), dtype=jnp.float32))
            return jax.eval_shape(init_fn)["params"] if eval_only else init_fn()["params"]

          @nn.compact
          def __call__(self, x):
            w = self.param("other_weight", nn.initializers.ones, (4, 8))
            return x @ w

        bad_model = _MismatchedModel()
        bad_init = functools.partial(bad_model.init_weights, rng=jax.random.PRNGKey(0))
        with self.assertRaises(ValueError):
          max_utils.setup_initial_state(
              model=bad_model,
              tx=tx,
              config=config,
              mesh=mesh,
              weights_init_fn=bad_init,
              checkpoint_manager=mngr,
              checkpoint_item="unet_state",
              training=True,
          )


if __name__ == "__main__":
  absltest.main()
