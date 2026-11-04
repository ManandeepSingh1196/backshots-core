"""run_jobs: process pool parity, ordering, error propagation (ticket T057)."""

import math
from pathlib import Path

import pytest

from bt.core.errors import ConfigError, DataError
from bt.research.simulate import BASELINE, SimJob, StressScenario, run_jobs
from bt.runs.config import RunConfig, load_config
from tests.support.examples import EXAMPLES_SOURCE
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR

BASE = [
    "run.strategy=ma_cross",
    f'run.strategies=["{EXAMPLES_SOURCE}"]',
    "run.start=2023-03-01",
    "run.end=2023-12-31",
    'universe.symbols=["BTCUSDT", "ETHUSDT"]',
    "universe.kind=spot",
    "costs.slippage.model=fixed_bps",
    "costs.slippage.bps=5",
]


def cfg(fast: int, slow: int, *extra: str) -> RunConfig:
    return load_config(None, [*BASE, f"params.fast={fast}", f"params.slow={slow}", *extra])


def jobs() -> list[SimJob]:
    return [
        SimJob(cfg(5, 20)),
        SimJob(cfg(8, 30)),
        SimJob(cfg(5, 20), StressScenario("slip3", slippage_mult=3.0)),
        SimJob(cfg(10, 40), StressScenario("slip2", slippage_mult=2.0, extra_delay_bars=1)),
    ]


def same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def test_workers_one_and_two_agree_in_job_order() -> None:
    js = jobs()
    inline = run_jobs(js, data_dir=CROSSCHECK_DIR, workers=1)
    pooled = run_jobs(js, data_dir=CROSSCHECK_DIR, workers=2)
    assert [r.scenario for r in inline] == [j.scenario.name for j in js]
    assert [r.scenario for r in pooled] == [r.scenario for r in inline]
    assert [r.config for r in pooled] == [r.config for r in inline]
    assert len({tuple(r.equity_after_tax) for r in inline}) == 4  # the jobs really differ
    for a, b in zip(inline, pooled, strict=True):
        assert a.metrics.keys() == b.metrics.keys()
        for k, v in a.metrics.items():
            assert same(v, b.metrics[k]), k
        assert a.equity_after_tax == b.equity_after_tax
        assert a.ts == b.ts


def test_failing_job_propagates_error_type() -> None:
    bad = load_config(None, [*BASE, 'universe.symbols=["ZZZUSDT"]'])
    js = [SimJob(cfg(5, 20)), SimJob(bad, BASELINE)]
    with pytest.raises(DataError):
        run_jobs(js, data_dir=CROSSCHECK_DIR, workers=2)
    with pytest.raises(DataError):
        run_jobs(js, data_dir=CROSSCHECK_DIR, workers=1)


@pytest.mark.parametrize("workers", [0, -1])
def test_bad_workers_raises(workers: int, tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        run_jobs(jobs(), data_dir=tmp_path, workers=workers)
