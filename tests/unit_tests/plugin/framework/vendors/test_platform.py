# Copyright (c) 2025, BAAI. All rights reserved.
#
# See LICENSE for license information.

import os
import sys
import types
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from megatron.plugin.platform import platform_manager


class _FakeDeviceProps:
    total_memory = 1024


class _FakeTensor:
    def __init__(self, device):
        self.device = device
        self.pinned = False

    def pin_memory(self):
        self.pinned = True
        return self

    def is_pinned(self):
        return self.pinned


class _FakeGraph:
    def __init__(self):
        self.replayed = False

    def replay(self):
        self.replayed = True


class _FakeMstx:
    def mstx_range(self, msg, *args, **kwargs):
        return ("range", msg)

    def range_start(self, msg, *args, **kwargs):
        return ("push", msg)

    def range_end(self, *args, **kwargs):
        return "pop"


class _FakeBrtx:
    """Stand-in for torch_supa.supa.brtx range markers."""

    def range(self, msg, *args, **kwargs):
        return ("range", msg)

    def range_push(self, msg, *args, **kwargs):
        return ("push", msg)

    def range_pop(self, *args, **kwargs):
        return "pop"


class _FakeAccelerator:
    Stream = "stream-type"
    Event = "event-type"
    MemPool = "pool-type"
    BFloat16Tensor = "bf16-tensor"
    ByteTensor = "byte-tensor"
    DoubleTensor = "double-tensor"
    FloatTensor = "float-tensor"
    HalfTensor = "half-tensor"
    IntTensor = "int-tensor"
    LongTensor = "long-tensor"
    MUSAGraph = _FakeGraph
    TopsGraph = _FakeGraph
    NPUGraph = _FakeGraph
    SUPAGraph = _FakeGraph
    default_generators = ("gen0",)

    def __init__(self, available=True, fp16=True, bf16=True):
        self._available = available
        self._fp16 = fp16
        self._bf16 = bf16
        self.amp = "amp"
        self.mstx = _FakeMstx()
        self.brtx = _FakeBrtx()

    def is_available(self):
        return self._available

    def device_count(self):
        return 2

    def get_device_properties(self, device_index=None):
        return _FakeDeviceProps()

    def get_device_capability(self, device_index=None):
        return (8, 0)

    def set_device(self, device_index):
        self.device_index = device_index

    def current_device(self):
        return 1

    def synchronize(self, device_index=None):
        return ("sync", device_index)

    def set_rng_state(self, state, device_index=None):
        return ("set_rng", state, device_index)

    def get_rng_state(self, device=None):
        return ("rng", device)

    def manual_seed(self, seed):
        return ("seed", seed)

    def manual_seed_all(self, seed):
        return ("seed_all", seed)

    def initial_seed(self):
        return 123

    def stream(self, stream):
        return ("stream", stream)

    def set_stream(self, stream):
        return ("set_stream", stream)

    def current_stream(self, device_index=None):
        return ("current_stream", device_index)

    def default_stream(self, device_index=None):
        return ("default_stream", device_index)

    def use_mem_pool(self, pool):
        return ("pool", pool)

    def empty_cache(self):
        return "empty"

    def memory_allocated(self, device_index=None):
        return 24

    def max_memory_allocated(self, device_index=None):
        return 48

    def reset_max_memory_allocated(self, device_index=None):
        return "reset_alloc"

    def memory_cached(self, device_index=None):
        return 64

    def max_memory_cached(self, device_index=None):
        return 128

    def reset_max_memory_cached(self, device_index=None):
        return "reset_cached"

    def memory_stats(self, device_index=None):
        return {"device": device_index}

    def reset_peak_memory_stats(self, device_index=None):
        return "reset_peak"

    def memory_reserved(self, device_index=None):
        return 96

    def max_memory_reserved(self, device_index=None):
        return 192

    def is_bf16_supported(self):
        return self._bf16

    def is_fp16_supported(self):
        return self._fp16

    def graph(self, graph, pool=None, stream=None):
        return ("capture", graph, pool, stream)


class _FakeDevice:
    def __init__(self, device_type, index=None):
        self.type = device_type
        self.index = index

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"


def _fake_torch_for_platform(accelerator_name, accelerator):
    fake_nvtx = types.SimpleNamespace(
        range=lambda msg: ("nvtx_range", msg),
        range_push=lambda msg: ("nvtx_push", msg),
        range_pop=lambda: "nvtx_pop",
    )
    fake_cuda = types.SimpleNamespace(nvtx=fake_nvtx)

    def _fake_device(name, index=None):
        """Mock torch.device() with torch.device-like attributes and formatting."""
        return _FakeDevice(name, index)

    fake_torch = types.SimpleNamespace(
        float="float",
        half="half",
        bfloat16="bf16",
        random="random-module",
        cuda=fake_cuda,
        device=_fake_device,
    )
    setattr(fake_torch, accelerator_name, accelerator)
    if accelerator_name == "cuda":
        fake_torch.cuda = accelerator
        fake_torch.cuda.nvtx = fake_nvtx
    return fake_torch


class TestMockedVendorPlatforms(unittest.TestCase):
    """Cover platform wrappers without requiring real vendor hardware."""

    def test_cuda_platform_rejects_compatibility_facade_with_native_device_type(self):
        """A torch.cuda compatibility facade must not register as native CUDA."""
        module = __import__("megatron.plugin.platform.platform_cuda", fromlist=["PlatformCUDA"])

        accelerator = _FakeAccelerator()
        fake_torch = _fake_torch_for_platform("cuda", accelerator)
        fake_torch.device = lambda name, index=None: types.SimpleNamespace(type="gcu")

        with (
            patch.dict(sys.modules, {"torch": fake_torch}),
            patch.object(module, "torch", fake_torch),
        ):
            self.assertFalse(module.PlatformCUDA().is_available())

    def test_cuda_platform_accepts_matching_native_device_type(self):
        """Native CUDA remains available when the device identity is consistent."""
        module = __import__("megatron.plugin.platform.platform_cuda", fromlist=["PlatformCUDA"])

        accelerator = _FakeAccelerator()
        fake_torch = _fake_torch_for_platform("cuda", accelerator)
        fake_torch.device = lambda name, index=None: types.SimpleNamespace(type="cuda")

        with (
            patch.dict(sys.modules, {"torch": fake_torch}),
            patch.object(module, "torch", fake_torch),
        ):
            self.assertTrue(module.PlatformCUDA().is_available())

    def _exercise_accelerator_platform(
        self,
        module_path,
        class_name,
        accelerator_name,
        device_prefix,
        visible_env,
        graph_ctor_name,
        extra_modules=None,
        triton_supported=None,
        capability_expected=(8, 0),
        range_expected=(("nvtx_range", "msg"), ("nvtx_push", "msg"), "nvtx_pop"),
    ):
        module = __import__(module_path, fromlist=[class_name])
        platform_cls = getattr(module, class_name)
        accelerator = _FakeAccelerator()
        fake_torch = _fake_torch_for_platform(accelerator_name, accelerator)
        module_updates = {"torch": fake_torch}
        if extra_modules:
            module_updates.update(extra_modules(accelerator))
        if device_prefix == "txda":
            fake_torch.txda = accelerator

        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, module_updates))
            stack.enter_context(patch.object(module, "torch", fake_torch))
            for name, value in module_updates.items():
                if name != "torch":
                    stack.enter_context(patch.object(module, name, value, create=True))
            platform = platform_cls()
            self.assertTrue(platform.is_available())
            self.assertEqual(platform.get_device_properties(0).total_memory, 1024)
            self.assertEqual(platform.get_device_capability(0), capability_expected)
            self.assertFalse(platform.is_synchronized_device())
            self.assertFalse(platform.use_host_timers())
            self.assertFalse(platform.resolves_data_dependency())
            self.assertFalse(platform.handles_memory_backpressure())
            self.assertEqual(platform.device_name(), device_prefix)
            self.assertEqual(platform.device_name(3), f"{device_prefix}:3")
            # platform.device(2) returns a torch.device object, check its string representation
            device_obj = platform.device(2)
            self.assertEqual(str(device_obj), f"{device_prefix}:2")
            self.assertEqual(device_obj.type, device_prefix)
            self.assertEqual(device_obj.index, 2)
            self.assertEqual(platform.current_device(), 1)
            self.assertEqual(platform.current_device_name(), f"{device_prefix}:1")
            self.assertEqual(platform.device_count(), 2)
            self.assertEqual(platform.synchronize(0), ("sync", 0))
            self.assertEqual(platform.random(), "random-module")
            self.assertEqual(platform.set_rng_state("state"), ("set_rng", "state", None))
            self.assertEqual(platform.set_rng_state("state", 1), ("set_rng", "state", 1))
            self.assertEqual(platform.get_rng_state(), ("rng", None))
            self.assertEqual(platform.get_rng_state(1), ("rng", 1))
            self.assertEqual(platform.manual_seed(7), ("seed", 7))
            self.assertEqual(platform.manual_seed_all(8), ("seed_all", 8))
            self.assertEqual(platform.initial_seed(), 123)
            self.assertEqual(platform.default_generators, ("gen0",))
            self.assertEqual(platform.Stream, "stream-type")
            self.assertEqual(platform.stream("s"), ("stream", "s"))
            self.assertEqual(platform.set_stream("s"), ("set_stream", "s"))
            self.assertEqual(platform.current_stream(0), ("current_stream", 0))
            self.assertEqual(platform.default_stream(0), ("default_stream", 0))
            self.assertEqual(platform.MemPool, "pool-type")
            self.assertEqual(platform.use_mem_pool("pool"), ("pool", "pool"))
            self.assertEqual(platform.Event, "event-type")
            self.assertEqual(platform.empty_cache(), "empty")
            self.assertEqual(platform.memory_allocated(0), 24)
            self.assertEqual(platform.max_memory_allocated(0), 48)
            self.assertEqual(platform.reset_max_memory_allocated(0), "reset_alloc")
            self.assertEqual(platform.memory_cached(0), 64)
            self.assertEqual(platform.max_memory_cached(0), 128)
            self.assertEqual(platform.reset_max_memory_cached(0), "reset_cached")
            self.assertEqual(platform.memory_stats(0), {"device": 0})
            self.assertEqual(platform.reset_peak_memory_stats(0), "reset_peak")
            self.assertEqual(platform.memory_reserved(0), 96)
            self.assertEqual(platform.max_memory_reserved(0), 192)
            self.assertEqual(platform.total_memory(0), 1024)
            self.assertEqual(platform.available_memory(0), 1000)
            self.assertTrue(platform.is_fp16_supported())
            self.assertTrue(platform.is_bf16_supported())
            self.assertEqual(platform.supported_dtypes(), ["float", "half", "bf16"])
            self.assertEqual(platform.amp(), "amp")
            self.assertEqual(platform.range("msg"), range_expected[0])
            self.assertEqual(platform.range_push("msg"), range_expected[1])
            self.assertEqual(platform.range_pop(), range_expected[2])
            graph = platform.create_graph()
            if graph is None:
                graph = _FakeGraph()
            else:
                self.assertIsInstance(graph, _FakeGraph)
            self.assertEqual(
                platform.capture_to_graph(graph, "pool", "stream"),
                ("capture", graph, "pool", "stream"),
            )
            platform.replay_graph(graph)
            self.assertTrue(graph.replayed)
            self.assertEqual(platform.BFloat16Tensor, "bf16-tensor")
            self.assertEqual(platform.ByteTensor, "byte-tensor")
            self.assertEqual(platform.DoubleTensor, "double-tensor")
            self.assertEqual(platform.FloatTensor, "float-tensor")
            self.assertEqual(platform.HalfTensor, "half-tensor")
            self.assertEqual(platform.IntTensor, "int-tensor")
            self.assertEqual(platform.LongTensor, "long-tensor")
            tensor = _FakeTensor(f"{device_prefix}:0")
            self.assertIs(platform.pin_memory(tensor), tensor)
            self.assertTrue(platform.is_pinned(tensor))
            self.assertTrue(platform.on_accelerator(tensor))
            self.assertFalse(platform.on_accelerator(_FakeTensor("cpu")))
            env = {}
            platform.set_visible_devices_envs(env, [1, 3])
            self.assertEqual(platform.visible_devices_envs(), [visible_env])
            self.assertEqual(env[visible_env], "1,3")
            self.assertIsNone(platform.lazy_call(lambda: None))
            self.assertEqual(platform.is_triton_supported(), triton_supported)
            self.assertIsNone(platform.get_compile_backend())
            self.assertIsNone(platform.set_compile_backend("inductor"))
            self.assertIsNone(platform.temperature())
            self.assertIsNone(platform.power_draw())
            self.assertIsNone(platform.utilization())
            self.assertIsNone(platform.clock_rate())

            accelerator._available = False
            accelerator._bf16 = False
            self.assertFalse(platform.is_fp16_supported())
            self.assertFalse(platform.is_bf16_supported())

    def test_musa_platform_wrapper_contract_with_mock_backend(self):
        self._exercise_accelerator_platform(
            "megatron.plugin.platform.platform_musa",
            "PlatformMUSA",
            "musa",
            "musa",
            "MUSA_VISIBLE_DEVICES",
            "MUSAGraph",
        )

    def test_enflame_platform_wrapper_contract_with_mock_backend(self):
        self._exercise_accelerator_platform(
            "megatron.plugin.platform.platform_enflame",
            "PlatformENFLAME",
            "gcu",
            "gcu",
            "TOPS_VISIBLE_DEVICES",
            "TopsGraph",
            capability_expected=(10, 8),
        )

    def test_txda_platform_wrapper_contract_with_mock_backend(self):
        def extras(accelerator):
            return {
                "torch_txda": types.SimpleNamespace(transfer_to_txda=lambda value: value),
                "flag_gems": types.SimpleNamespace(),
            }

        self._exercise_accelerator_platform(
            "megatron.plugin.platform.platform_txda",
            "PlatformTXDA",
            "cuda",
            "txda",
            "TXDA_VISIBLE_DEVICES",
            "CUDAGraph",
            extras,
        )

    def test_supa_platform_wrapper_contract_with_mock_backend(self):
        def extras(accelerator):
            return {"torch_supa": types.SimpleNamespace(supa=accelerator)}

        self._exercise_accelerator_platform(
            "megatron.plugin.platform.platform_supa",
            "PlatformSUPA",
            "supa",
            "supa",
            "SUPA_VISIBLE_DEVICES",
            "SUPAGraph",
            extras,
            triton_supported=False,
            range_expected=(("range", "msg"), ("push", "msg"), "pop"),
        )

    def test_npu_platform_wrapper_contract_with_mock_backend(self):
        module = __import__("megatron.plugin.platform.platform_npu", fromlist=["PlatformNPU"])
        accelerator = _FakeAccelerator()
        fake_torch = _fake_torch_for_platform("npu", accelerator)
        fake_torch_npu = types.SimpleNamespace(npu=accelerator)
        with (
            patch.dict(sys.modules, {"torch": fake_torch, "torch_npu": fake_torch_npu}),
            patch.object(module, "torch", fake_torch),
            patch.object(module, "torch_npu", fake_torch_npu, create=True),
        ):
            platform = module.PlatformNPU()
            self.assertTrue(platform.is_available())
            self.assertEqual(platform.device_name(2), "npu:2")
            self.assertEqual(str(platform.device(2)), "npu:2")
            self.assertEqual(platform.default_generators, ("gen0",))
            self.assertEqual(platform.MemPool, "pool-type")
            self.assertEqual(platform.use_mem_pool("pool"), ("pool", "pool"))
            self.assertTrue(platform.is_fp16_supported())
            self.assertTrue(platform.is_bf16_supported())
            self.assertEqual(platform.range("x"), ("range", "x"))
            self.assertEqual(platform.range_push("x"), ("push", "x"))
            self.assertEqual(platform.range_pop(), "pop")
            graph = platform.create_graph()
            self.assertIsInstance(graph, _FakeGraph)
            self.assertEqual(platform.capture_to_graph(graph), ("capture", graph, None, None))
            platform.replay_graph(graph)
            self.assertTrue(graph.replayed)
            self.assertEqual(platform.visible_devices_envs(), ["ASCEND_RT_VISIBLE_DEVICES"])


class TestNPUPatchesManager(unittest.TestCase):
    """NPU patch registration must be repeatable without hiding conflicting replacements."""

    def setUp(self):
        module = __import__("megatron.plugin.platform.platform_npu", fromlist=["PatchesManager"])
        self.manager = module.PatchesManager
        registry = patch.object(self.manager, "patches_info", {})
        registry.start()
        self.addCleanup(registry.stop)

        self.target = types.ModuleType("_megatron_test_npu_patch_target")
        self.target.function = lambda value: value
        # Scope cleanup to the fake module: patch.dict would restore the whole
        # sys.modules snapshot and drop modules lazily imported by apply_patches().
        sys.modules[self.target.__name__] = self.target
        self.addCleanup(sys.modules.pop, self.target.__name__, None)
        self.target_name = f"{self.target.__name__}.function"

    def test_repeated_replacement_registration_is_noop(self):
        def replacement(value):
            return value + 1

        self.manager.register_patch(self.target_name, replacement)
        self.manager.register_patch(self.target_name, replacement)
        self.manager.apply_patches()
        registered_patch = self.manager.get_patch(self.target_name)

        self.manager.register_patch(self.target_name, replacement)
        self.assertTrue(registered_patch.is_applied)
        self.manager.apply_patches()
        self.assertIs(self.target.function, replacement)
        self.assertEqual(self.target.function(2), 3)

    def test_different_replacement_requires_force(self):
        def first(value):
            return value + 1

        def second(value):
            return value + 2

        def double_wrapper(function):
            def wrapped(value):
                return function(value) * 2

            return wrapped

        self.manager.register_patch(self.target_name, first)
        self.manager.register_patch(self.target_name, double_wrapper)
        self.manager.apply_patches()
        applied_function = self.target.function
        with self.assertRaisesRegex(RuntimeError, "the patch of function exist"):
            self.manager.register_patch(self.target_name, second)
        self.assertIs(self.target.function, applied_function)
        self.assertIs(self.manager.get_patch(self.target_name).patch_func, first)
        self.assertEqual(self.target.function(2), 6)

        self.manager.register_patch(self.target_name, second, force_patch=True)
        self.manager.apply_patches()
        self.assertIs(self.manager.get_patch(self.target_name).patch_func, second)
        self.assertEqual(self.target.function(2), 8)

        self.manager.register_patch(self.target_name, None, force_patch=True)
        self.manager.apply_patches()
        self.assertIsNone(self.manager.get_patch(self.target_name).patch_func)
        self.assertEqual(self.target.function(2), 4)

    def test_repeated_wrapper_registration_preserves_applied_function(self):
        wrapped_functions = []

        def increment_wrapper(function):
            wrapped_functions.append(function)

            def wrapped(value):
                return function(value) + 1

            return wrapped

        self.manager.register_patch(self.target_name, increment_wrapper)
        self.manager.apply_patches()
        applied_function = self.target.function

        self.manager.register_patch(self.target_name, increment_wrapper)
        self.manager.apply_patches()
        self.assertIs(self.target.function, applied_function)
        self.assertEqual(len(wrapped_functions), 1)
        self.assertEqual(self.target.function(2), 3)

    def test_wrapper_removal_reapplies_remaining_wrappers(self):
        def replacement(value):
            return value + 1

        def add_ten_wrapper(function):
            def wrapped(value):
                return function(value) + 10

            return wrapped

        def double_wrapper(function):
            def wrapped(value):
                return function(value) * 2

            return wrapped

        self.manager.register_patch(self.target_name, replacement)
        self.manager.register_patch(self.target_name, add_ten_wrapper)
        self.manager.register_patch(self.target_name, double_wrapper)
        self.manager.apply_patches()
        self.assertEqual(self.target.function(1), 24)

        self.manager.remove_wrappers(self.target_name, "add_ten_wrapper")
        self.manager.register_patch(self.target_name, replacement)
        self.manager.register_patch(self.target_name, double_wrapper)
        self.manager.apply_patches()
        self.assertEqual(self.target.function(1), 4)

        self.manager.remove_wrappers(self.target_name, None)
        self.manager.apply_patches()
        self.assertIs(self.target.function, replacement)
        self.assertEqual(self.target.function(1), 2)

        self.manager.remove_wrappers(self.target_name, None, remove_check=False)
        self.assertTrue(self.manager.get_patch(self.target_name).is_applied)
        with self.assertRaisesRegex(RuntimeError, "has not remove anything"):
            self.manager.remove_wrappers(self.target_name, "missing_wrapper")
        self.assertTrue(self.manager.get_patch(self.target_name).is_applied)

    def test_remove_patches_allows_reregistering_same_functions(self):
        original = self.target.function

        def replacement(value):
            return value + 1

        def double_wrapper(function):
            def wrapped(value):
                return function(value) * 2

            return wrapped

        for _ in range(2):
            self.manager.register_patch(self.target_name, replacement)
            self.manager.register_patch(self.target_name, double_wrapper)
            self.manager.apply_patches()
            self.assertEqual(self.target.function(2), 6)

            self.manager.remove_patches()
            self.assertIs(self.target.function, original)
            self.assertEqual(self.target.function(2), 2)


class TestKunLunXinDeviceContract(unittest.TestCase):
    """Pin the kunlunxin identity/device-string split.

    KunLunXin drives XPU through torch_xmlir, which exposes the hardware via the
    torch CUDA API. Its torch device type is therefore 'cuda' while its vendor
    identity is 'kunlunxin'. These assertions run on any host, unlike the
    registry-driven TestAllRegisteredPlatformsContract, which skips kunlunxin on
    a CUDA box.
    """

    def setUp(self):
        from megatron.plugin.platform.platform_kunlunxin import PlatformKunLunXin

        self.platform = PlatformKunLunXin()

    def test_platform_name_is_vendor_identity(self):
        """platform_name() is the registry and override-registry key."""
        self.assertEqual(self.platform.platform_name(), "kunlunxin")
        self.assertEqual(self.platform._name, "kunlunxin")

    def test_device_name_is_cuda(self):
        """device_name() must be the torch device type, not the vendor name."""
        self.assertEqual(self.platform.device_name(), "cuda")
        self.assertEqual(self.platform.device_name(3), "cuda:3")

    def test_device_name_is_parseable_by_torch(self):
        """Regression: torch rejected 'kunlunxin' at every device= call site."""
        import torch

        self.assertEqual(torch.device(self.platform.device_name()).type, torch.device("cuda").type)
        self.assertEqual(torch.device(self.platform.device_name(2)).index, 2)

    def test_device_name_matches_inherited_device_namespace(self):
        """device() must use the runtime's CUDA-compatible namespace."""
        import torch

        self.assertEqual(self.platform.device(1), torch.device("cuda", 1))

    def test_override_vendor_resolves_to_kunlunxin(self):
        """The override registry must still select kunlunxin implementations."""
        from megatron.plugin import decorators

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MG_FL_PREFER", None)
            with patch.object(platform_manager, "cur_platform", self.platform):
                self.assertEqual(decorators._get_preferred_vendor(), "kunlunxin")


class TestSupaDeviceContract(unittest.TestCase):
    """Pin the supa platform device contract.

    Biren SUPA is an independent torch device type: torch_supa renames
    PrivateUse1 to 'supa', so tensors report .device.type == 'supa'.
    transfer_to_supa patches torch.cuda so fl core's hardcoded torch.cuda.*
    call sites resolve to the SUPA device. SUPA uses 'supa' for both:
    platform_name() == 'supa' is the vendor identity / override key, and
    device_name() == 'supa' is the torch device type.
    """

    def setUp(self):
        from megatron.plugin.platform.platform_supa import PlatformSUPA

        self.platform = PlatformSUPA()

    def test_platform_name_is_vendor_identity(self):
        """platform_name() is the registry and override-registry key."""
        self.assertEqual(self.platform.platform_name(), "supa")
        self.assertEqual(self.platform._name, "supa")

    def test_device_name_is_supa(self):
        """device_name() is the native torch device type 'supa' (not 'cuda')."""
        self.assertEqual(self.platform.device_name(), "supa")
        self.assertEqual(self.platform.device_name(0), "supa:0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
