"""Use-cases shared by the CLI, the API and the CI gate."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from evalp.compare import Comparison, PairwiseSummary, compare_runs, pairwise_compare
from evalp.config import Settings
from evalp.datasets import load_dataset
from evalp.domain import RunBundle, RunRecord
from evalp.graders import build_grader
from evalp.judges import ClaudeJudge, FakeJudge, Judge
from evalp.prompts import PromptRegistry
from evalp.runner import Runner, RunnerConfig
from evalp.storage.base import RunStore, load_bundle
from evalp.suite import SuiteSpec
from evalp.targets import Target, build_target

TargetFactory = Callable[[dict[str, Any], PromptRegistry, Settings], Target]


def build_judge(spec: dict[str, Any], settings: Settings) -> Judge:
    kind = spec.get("type", settings.judge_provider)
    if kind == "fake":
        return FakeJudge(position_bias=spec.get("position_bias"))
    if kind == "claude":
        return ClaudeJudge(
            model=spec.get("model", settings.judge_model),
            effort=spec.get("effort", settings.judge_effort),
            max_tokens=spec.get("max_tokens", settings.judge_max_tokens),
        )
    raise ValueError(f"unknown judge type {kind!r}")


class EvalService:
    def __init__(
        self,
        settings: Settings,
        store: RunStore,
        judge: Judge,
        prompts: PromptRegistry,
        *,
        target_factory: TargetFactory = build_target,
    ) -> None:
        self.settings = settings
        self.store = store
        self.judge = judge
        self.prompts = prompts
        self.target_factory = target_factory

    def runner_config(self) -> RunnerConfig:
        s = self.settings
        return RunnerConfig(
            concurrency=s.concurrency,
            max_retries=s.max_retries,
            retry_base_seconds=s.retry_base_seconds,
            item_timeout_seconds=s.item_timeout_seconds,
            bootstrap_resamples=s.bootstrap_resamples,
            seed=s.seed,
            cache_enabled=s.cache_enabled,
        )

    def judge_for(self, suite: SuiteSpec) -> Judge:
        return build_judge(suite.judge, self.settings) if suite.judge else self.judge

    async def run_suite(self, suite: SuiteSpec, *, tags: list[str] | None = None, run_id: str | None = None) -> RunRecord:
        dataset = load_dataset(suite.dataset_path())
        judge = self.judge_for(suite)
        graders = [build_grader(g, judge, suite.base_dir) for g in suite.graders]
        target = self.target_factory(suite.target, self.prompts, self.settings)
        try:
            runner = Runner(self.store, self.runner_config())
            return await runner.run(
                suite=suite.name,
                dataset=dataset,
                split=suite.split,
                target=target,
                graders=graders,
                primary_metric=suite.primary_metric,
                judge_info=judge.config(),
                tags=tags,
                git_sha=os.environ.get("GITHUB_SHA"),
                run_id=run_id,
                concurrency=suite.concurrency,
            )
        finally:
            await target.aclose()

    async def bundle(self, run_id: str) -> RunBundle:
        b = await load_bundle(self.store, run_id)
        if b is None:
            raise KeyError(f"run {run_id!r} not found")
        return b

    def compare(self, baseline: RunBundle, candidate: RunBundle, suite: SuiteSpec | None = None) -> Comparison:
        gate = suite.gate if suite else None
        return compare_runs(
            baseline,
            candidate,
            metrics=suite.gate_metrics() if suite else None,
            alpha=gate.alpha if gate else 0.05,
            max_drop=gate.max_drop if gate else 0.02,
            min_score=gate.min_score if gate else None,
            resamples=self.settings.bootstrap_resamples,
            seed=self.settings.seed,
        )

    async def gate(self, suite: SuiteSpec, baseline: RunBundle, *, tags: list[str] | None = None) -> tuple[RunRecord, Comparison]:
        run = await self.run_suite(suite, tags=[*(tags or []), "gate"])
        candidate = await self.bundle(run.run_id)
        return run, self.compare(baseline, candidate, suite)

    async def pairwise(self, baseline: RunBundle, candidate: RunBundle, suite: SuiteSpec) -> PairwiseSummary:
        rubric = suite.pairwise_rubric or "Which response answers the question more correctly and completely?"
        rubric_path = suite.base_dir / rubric
        if rubric.endswith((".md", ".txt")) and rubric_path.exists():
            rubric = rubric_path.read_text(encoding="utf-8")
        return await pairwise_compare(
            baseline,
            candidate,
            load_dataset(suite.dataset_path()),
            self.judge_for(suite),
            rubric,
            concurrency=self.settings.concurrency,
            resamples=self.settings.bootstrap_resamples,
            seed=self.settings.seed,
        )
