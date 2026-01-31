# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for min_batch_size scheduler configuration."""

import time
from unittest.mock import Mock, patch

import pytest

from vllm.config import SchedulerConfig


pytestmark = pytest.mark.cpu_test


class TestMinBatchSizeConfig:
    """Test min_batch_size configuration validation."""

    def test_default_values(self):
        """Test default values for batch waiting config."""
        config = SchedulerConfig.default_factory()
        assert config.min_batch_size == 1
        assert config.min_batch_timeout_ms == 0.0

    def test_min_batch_size_validation(self):
        """Test min_batch_size must be >= 1."""
        with pytest.raises(Exception):  # pydantic validation error
            SchedulerConfig.default_factory(min_batch_size=0)

    def test_min_batch_timeout_validation(self):
        """Test min_batch_timeout_ms must be >= 0."""
        with pytest.raises(Exception):  # pydantic validation error
            SchedulerConfig.default_factory(min_batch_timeout_ms=-1.0)

    def test_valid_batch_waiting_config(self):
        """Test valid batch waiting configuration."""
        config = SchedulerConfig.default_factory(
            min_batch_size=8,
            min_batch_timeout_ms=50.0,
        )
        assert config.min_batch_size == 8
        assert config.min_batch_timeout_ms == 50.0


class TestEngineCoreShould_wait_for_batch:
    """Test _should_wait_for_batch behavior using mock."""

    def create_mock_engine_core(
        self,
        min_batch_size: int = 1,
        min_batch_timeout_ms: float = 0.0,
        num_running: int = 0,
        num_waiting: int = 0,
    ):
        """Create a mock EngineCore for testing batch waiting logic."""
        mock_core = Mock()
        mock_core.min_batch_size = min_batch_size
        mock_core.min_batch_timeout_s = min_batch_timeout_ms / 1000.0
        mock_core._batch_wait_start_time = None
        mock_core.scheduler = Mock()
        mock_core.scheduler.get_request_counts.return_value = (
            num_running,
            num_waiting,
        )
        return mock_core

    def test_disabled_when_min_batch_size_is_1(self):
        """Batch waiting disabled when min_batch_size <= 1."""
        from vllm.v1.engine.core import EngineCore

        mock_core = self.create_mock_engine_core(
            min_batch_size=1, num_waiting=1
        )
        result = EngineCore._should_wait_for_batch(mock_core)
        assert result is False

    def test_no_waiting_when_running_requests(self):
        """Don't wait if there are already running requests."""
        from vllm.v1.engine.core import EngineCore

        mock_core = self.create_mock_engine_core(
            min_batch_size=4, num_running=2, num_waiting=1
        )
        result = EngineCore._should_wait_for_batch(mock_core)
        assert result is False

    def test_no_waiting_when_batch_full(self):
        """Don't wait if we already have min_batch_size requests."""
        from vllm.v1.engine.core import EngineCore

        mock_core = self.create_mock_engine_core(
            min_batch_size=4, num_running=0, num_waiting=4
        )
        result = EngineCore._should_wait_for_batch(mock_core)
        assert result is False

    def test_no_waiting_when_no_requests(self):
        """Don't wait if there are no waiting requests."""
        from vllm.v1.engine.core import EngineCore

        mock_core = self.create_mock_engine_core(
            min_batch_size=4, num_running=0, num_waiting=0
        )
        result = EngineCore._should_wait_for_batch(mock_core)
        assert result is False

    def test_should_wait_when_batch_not_full(self):
        """Wait if batch not full and no timeout/timeout not reached."""
        from vllm.v1.engine.core import EngineCore

        mock_core = self.create_mock_engine_core(
            min_batch_size=4,
            min_batch_timeout_ms=100.0,
            num_running=0,
            num_waiting=2,
        )
        # First call should return True (start waiting)
        result = EngineCore._should_wait_for_batch(mock_core)
        assert result is True
        assert mock_core._batch_wait_start_time is not None

    def test_timeout_triggers_scheduling(self):
        """Scheduling proceeds when timeout is reached."""
        from vllm.v1.engine.core import EngineCore

        mock_core = self.create_mock_engine_core(
            min_batch_size=4,
            min_batch_timeout_ms=10.0,  # 10ms timeout
            num_running=0,
            num_waiting=2,
        )
        # Simulate wait started in the past
        mock_core._batch_wait_start_time = time.time() - 0.020  # 20ms ago

        result = EngineCore._should_wait_for_batch(mock_core)
        assert result is False  # Should proceed after timeout
        assert mock_core._batch_wait_start_time is None  # Timer reset

    def test_infinite_wait_with_zero_timeout(self):
        """When timeout is 0, wait indefinitely for batch."""
        from vllm.v1.engine.core import EngineCore

        mock_core = self.create_mock_engine_core(
            min_batch_size=4,
            min_batch_timeout_ms=0.0,  # Infinite wait
            num_running=0,
            num_waiting=2,
        )
        # Simulate long wait
        mock_core._batch_wait_start_time = time.time() - 10.0  # 10 seconds ago

        result = EngineCore._should_wait_for_batch(mock_core)
        assert result is True  # Should still wait
