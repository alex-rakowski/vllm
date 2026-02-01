# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
import asyncio
from unittest.mock import Mock, patch
from vllm.config import VllmConfig, SchedulerConfig, ParallelConfig

# Mock Engine classes
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import DPAsyncMPClient
from vllm.v1.engine.async_llm import AsyncLLM

class TestAdjustableScheduler(unittest.TestCase):
    
    def setUp(self):
        # Create a simple container for our test
        self.vllm_config = Mock()
        self.vllm_config.scheduler_config = SchedulerConfig.default_factory()
        self.vllm_config.parallel_config = ParallelConfig()
        self.vllm_config.model_config = Mock()
        self.vllm_config.model_config.is_moe = False
        self.vllm_config.model_config.enforce_eager = True

    def test_engine_core_config_update(self):
        """Verify EngineCore updates its local mirrors and config object."""
        core = Mock(spec=EngineCore)
        core.vllm_config = self.vllm_config
        core.min_batch_size = 1
        core.min_batch_timeout_s = 0.0
        core.enable_adaptive_batching = False
        core.adaptive_batch_max_wait_s = 0.0
        
        # Call the real implementation
        EngineCore.update_scheduler_config(core, {
            "min_batch_size": 8,
            "min_batch_timeout_ms": 100.0,
            "enable_adaptive_batching": True,
            "adaptive_batch_max_wait_ms": 50.0
        })
        
        # Check mirrors
        self.assertEqual(core.min_batch_size, 8)
        self.assertEqual(core.min_batch_timeout_s, 0.1)
        self.assertEqual(core.enable_adaptive_batching, True)
        self.assertEqual(core.adaptive_batch_max_wait_s, 0.05)
        
        # Check config object
        self.assertEqual(self.vllm_config.scheduler_config.min_batch_size, 8)

    def test_async_llm_propagation(self):
        """Verify AsyncLLM propagates updates."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            mock_client = Mock()
            fut = loop.create_future()
            fut.set_result(None)
            mock_client.update_scheduler_config_async = Mock(return_value=fut)
            
            engine = Mock(spec=AsyncLLM)
            engine.vllm_config = self.vllm_config
            engine.engine_core = mock_client
            
            loop.run_until_complete(AsyncLLM.update_scheduler_config(engine, {"min_batch_size": 16}))
            
            mock_client.update_scheduler_config_async.assert_called_once_with({"min_batch_size": 16})
            self.assertEqual(self.vllm_config.scheduler_config.min_batch_size, 16)
        finally:
            loop.close()

    def test_dp_client_broadcast(self):
        """Verify DP client broadcasts utility calls."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            self.vllm_config.parallel_config.data_parallel_size = 2
            
            # Setup for DP client init
            def mock_init(curr_self, vllm_config, *args, **kwargs):
                curr_self.vllm_config = vllm_config
                curr_self.core_engines = [b'eng0', b'eng1']
                curr_self.stats_update_address = "dummy"
                curr_self.ctx = Mock()
                curr_self.resources = Mock()
                curr_self.resources.engine_ranks_managed = [0, 1]
                curr_self.client_index = 0
                curr_self.client_count = 1
                curr_self.engines_running = True
                curr_self.current_wave = 0
                curr_self.lb_engines = [[0, 0], [0, 0]]
            
            with patch('vllm.v1.engine.core_client.DPAsyncMPClient.__init__', mock_init):
                client = DPAsyncMPClient(self.vllm_config, Mock(), False)
                
                with patch.object(client, '_call_utility_async') as mock_call:
                    fut = loop.create_future()
                    fut.set_result({"some": "config"})
                    mock_call.return_value = fut
                    
                    # Import locally to avoid shadowing issue
                    from vllm.v1.engine.core_client import DPAsyncMPClient as TargetClass
                    loop.run_until_complete(TargetClass.call_utility_async(client, "update_scheduler_config", {"min_batch_size": 4}))
                    
                    self.assertEqual(mock_call.call_count, 2)
        finally:
            loop.close()

if __name__ == '__main__':
    unittest.main()
