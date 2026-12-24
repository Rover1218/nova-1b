from __future__ import annotations

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from llmdata.sources import HfParquetSource, filter_rows, iter_unit_rows, with_retries
from llmdata.units import Unit


def _write(path, columns, row_group_size=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path, row_group_size=row_group_size)


@pytest.fixture()
def local_source(tmp_path):
    _write(tmp_path / "data" / "train-0.parquet", {"text": ["a", "b", "c", "d", "e"]})
    _write(tmp_path / "data" / "train-1.parquet", {"text": ["f", "g"]})
    _write(tmp_path / "data" / "test-0.parquet", {"text": ["nope"]})
    return HfParquetSource(
        "ignored/repo", "rev", ("data/train-*.parquet",),
        fs=fsspec.filesystem("file"), root=tmp_path.as_posix(), workers=2,
    )


def test_row_groups_lists_only_matching_files(local_source):
    assert local_source.row_groups() == {"data/train-0.parquet": 3, "data/train-1.parquet": 1}


def test_read_returns_requested_row_group(local_source):
    local_source.row_groups()
    assert local_source.read(Unit("data/train-0.parquet", 1), ["text"]) == {"text": ["c", "d"]}


def test_read_works_without_listing_first(local_source):
    assert local_source.read(Unit("data/train-1.parquet", 0), ["text"]) == {"text": ["f", "g"]}


def test_no_matching_files_is_an_error(tmp_path):
    source = HfParquetSource(
        "r", "v", ("nothing/*.parquet",), fs=fsspec.filesystem("file"), root=tmp_path.as_posix()
    )
    with pytest.raises(FileNotFoundError, match="nothing"):
        source.row_groups()


def test_filter_rows_keeps_only_permissive_code():
    rows = {"text": ["x = 1", "y = 2", "z = 3"], "license_type": ["permissive", "no_license", "permissive"]}
    kept, dropped = filter_rows(rows, "text", "license_type")
    assert kept == ["x = 1", "z = 3"]
    assert dropped == {"license": 1, "empty": 0}


def test_filter_rows_drops_null_and_blank_text():  # Review Focus 2
    kept, dropped = filter_rows({"text": [None, "   \n", "ok"]}, "text", None)
    assert kept == ["ok"]
    assert dropped == {"license": 0, "empty": 2}


def test_iter_unit_rows_preserves_order_with_many_workers(local_source):
    units = [Unit("data/train-0.parquet", i) for i in (2, 0, 1)] + [Unit("data/train-1.parquet", 0)]
    got = [(unit, rows["text"]) for unit, rows in iter_unit_rows(local_source, units, ["text"], workers=3)]
    assert got == [(units[0], ["e"]), (units[1], ["a", "b"]), (units[2], ["c", "d"]), (units[3], ["f", "g"])]


def test_iter_unit_rows_stops_cleanly_when_consumer_breaks(local_source):
    units = [Unit("data/train-0.parquet", i) for i in range(3)]
    rows_iter = iter_unit_rows(local_source, units, ["text"], workers=1)
    first_unit, _ = next(rows_iter)
    rows_iter.close()
    assert first_unit == units[0]


def test_iter_unit_rows_rejects_zero_workers(local_source):
    with pytest.raises(ValueError):
        list(iter_unit_rows(local_source, [], ["text"], workers=0))


def test_with_retries_recovers_from_transient_errors():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("blip")
        return "ok"

    assert with_retries(flaky, sleep=lambda seconds: None) == "ok"
    assert len(calls) == 3


def test_with_retries_gives_up_after_attempts():
    def broken():
        raise TimeoutError("down")

    with pytest.raises(TimeoutError):
        with_retries(broken, attempts=2, sleep=lambda seconds: None)


def _sleeps_until_give_up():
    sleeps = []

    def rate_limited():
        raise ConnectionError("429 Too Many Requests")

    with pytest.raises(ConnectionError):
        with_retries(rate_limited, sleep=sleeps.append)
    return sleeps


def test_with_retries_default_schedule_outlasts_a_rate_limit_window():
    sleeps = _sleeps_until_give_up()
    assert sum(sleeps) >= 300  # Hugging Face rate limits are counted over 5-minute windows
    assert max(sleeps) <= 75  # each single wait stays capped


def test_with_retries_jitters_waits_so_threads_do_not_retry_in_lockstep():
    assert _sleeps_until_give_up() != _sleeps_until_give_up()


def test_with_retries_does_not_retry_programming_errors():
    calls = []

    def bug():
        calls.append(1)
        raise KeyError("text")

    with pytest.raises(KeyError):
        with_retries(bug, sleep=lambda seconds: None)
    assert len(calls) == 1


def test_local_source_factory_reads_parquet_under_a_folder(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from llmdata.sources import local_source_factory
    from llmdata.units import list_units

    (tmp_path / "verified").mkdir()
    pq.write_table(pa.table({"messages": [[{"role": "user", "content": "hi"}]]}), tmp_path / "verified" / "v-0.parquet")
    source = local_source_factory(tmp_path)("ignored", "ignored", ("verified/*.parquet",))
    [unit] = list_units(source.row_groups())
    assert unit.path == "verified/v-0.parquet"
    assert source.read(unit, ("messages",)) == {"messages": [[{"role": "user", "content": "hi"}]]}
