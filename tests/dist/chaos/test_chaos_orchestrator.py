"""Tests for chaos engineering orchestrator."""

import pytest

from distllm.dist.chaos.chaos_orchestrator import (
    ChaosOrchestrator,
    FaultScenario,
    FaultType,
    FaultTarget,
    ScenarioGenerator,
    ExperimentResult,
)


def _healthy_chaos() -> ChaosOrchestrator:
    """Orchestrator with a recording injector and an always-healthy probe."""
    injected: list[FaultScenario] = []
    return ChaosOrchestrator(
        staging=True,
        fault_injector=lambda scenario: injected.append(scenario),
        health_checker=lambda: True,
    )


class TestFaultScenario:
    def test_scenario_creation(self):
        s = FaultScenario(FaultType.NODE_KILL, FaultTarget.WORKER, 30, 0.8)
        assert s.fault_type == FaultType.NODE_KILL
        assert s.target == FaultTarget.WORKER
        assert s.duration_s == 30
        assert s.intensity == 0.8

    def test_random_scenario(self):
        s = ScenarioGenerator.random_scenario(seed=42)
        assert isinstance(s.fault_type, FaultType)
        assert isinstance(s.target, FaultTarget)
        assert 0.0 < s.intensity <= 1.0

    def test_predefined_scenarios(self):
        scenarios = ScenarioGenerator.predefined_scenarios()
        assert len(scenarios) >= 5
        assert all(isinstance(s, FaultScenario) for s in scenarios)


class TestChaosOrchestrator:
    def test_run_scenario(self):
        chaos = _healthy_chaos()
        scenario = FaultScenario(FaultType.NODE_KILL, FaultTarget.WORKER, 5)
        result = chaos.run_scenario(scenario, timeout_s=30)
        assert isinstance(result, ExperimentResult)
        assert result.success is True
        assert result.recovery_time_s > 0

    def test_run_scenario_calls_injector(self):
        injected: list[FaultScenario] = []
        chaos = ChaosOrchestrator(
            staging=True,
            fault_injector=lambda scenario: injected.append(scenario),
            health_checker=lambda: True,
        )
        scenario = FaultScenario(FaultType.OOM, FaultTarget.WORKER, 5)
        chaos.run_scenario(scenario, timeout_s=30)
        assert injected == [scenario]

    def test_unhealthy_cluster_reports_failure(self):
        chaos = ChaosOrchestrator(
            staging=True,
            fault_injector=lambda scenario: None,
            health_checker=lambda: False,
        )
        result = chaos.run_scenario(
            FaultScenario(FaultType.NODE_KILL, FaultTarget.WORKER, 5),
            timeout_s=1,
        )
        assert result.success is False

    def test_metrics(self):
        chaos = _healthy_chaos()
        assert chaos.metrics["experiments_run"] == 0
        chaos.run_scenario(FaultScenario(FaultType.NODE_KILL, FaultTarget.WORKER, 5))
        assert chaos.metrics["experiments_run"] == 1
        assert 0 <= chaos.metrics["recovery_success_rate"] <= 1.0

    def test_run_suite(self):
        chaos = _healthy_chaos()
        results = chaos.run_suite()
        assert len(results) >= 5
        assert all(r.success for r in results)

    def test_missing_injector_raises(self):
        with pytest.raises(ValueError):
            ChaosOrchestrator(staging=True, health_checker=lambda: True)

    def test_missing_health_checker_raises(self):
        with pytest.raises(ValueError):
            ChaosOrchestrator(staging=True, fault_injector=lambda s: None)

    def test_config_error_is_not_swallowed(self, tmp_path):
        """A missing config file surfaces instead of silently running the
        predefined suite."""
        with pytest.raises(FileNotFoundError):
            ScenarioGenerator.from_config(str(tmp_path / "missing.yaml"))
