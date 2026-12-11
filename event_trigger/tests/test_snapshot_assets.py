import errno
from pathlib import Path
import shutil

from event_trigger.snapshot_assets import copier, MIN_BYTES


def files(tmp_path):
    source = tmp_path / "source"
    asset = source / "vendor/environment/model.obj"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"a" * (MIN_BYTES + 1))
    store = tmp_path / "runtime/.hybrid_snapshot_assets"
    return source, asset, store


def test_frozen_assets_share_bytes_but_never_depend_on_source_or_store(tmp_path):
    source, asset, store = files(tmp_path)
    copy = copier(source, store)
    first = tmp_path / "first.obj"
    second = tmp_path / "second.obj"
    copy(asset, first)
    copy(asset, second)
    assert first.stat().st_ino == second.stat().st_ino != asset.stat().st_ino
    asset.write_bytes(b"b" * (MIN_BYTES + 1))
    third = tmp_path / "third.obj"
    copy(asset, third)
    assert first.read_bytes() == b"a" * (MIN_BYTES + 1)
    assert third.read_bytes() == b"b" * (MIN_BYTES + 1)
    shutil.rmtree(store)
    shutil.rmtree(source)
    assert first.read_bytes() == second.read_bytes() == b"a" * (MIN_BYTES + 1)
    assert third.read_bytes() == b"b" * (MIN_BYTES + 1)
    assert not first.is_symlink()


def test_code_and_episode_observations_are_not_shared(tmp_path):
    source, asset, store = files(tmp_path)
    copy = copier(source, store)
    for filename in ("controller.py", "episode.png"):
        p = source / filename
        p.write_bytes(b"x" * (MIN_BYTES + 1))
        a = tmp_path / ("one-" + filename)
        b = tmp_path / ("two-" + filename)
        copy(p, a)
        copy(p, b)
        assert a.stat().st_ino != b.stat().st_ino
    assert not store.exists()


def test_cross_device_link_falls_back_to_independent_copy(tmp_path, monkeypatch):
    source, asset, store = files(tmp_path)

    def unavailable(*args):
        raise OSError(errno.EXDEV, "different filesystem")

    monkeypatch.setattr("event_trigger.snapshot_assets.os.link", unavailable)
    output = tmp_path / "frozen.obj"
    copier(source, store)(asset, output)
    shutil.rmtree(store)
    asset.unlink()
    assert output.read_bytes() == b"a" * (MIN_BYTES + 1)


def test_shared_store_reuses_assets_across_unrelated_episode_roots(
    tmp_path, monkeypatch
):
    from event_trigger.snapshot_assets import shared_store

    source, asset, _ = files(tmp_path)
    monkeypatch.setenv("EVENT_TRIGGER_ASSET_STORE", str(tmp_path / "shared"))
    first = tmp_path / "campaign-one" / "release.obj"
    first.parent.mkdir()
    second = tmp_path / "campaign-two" / "run.obj"
    second.parent.mkdir()
    copier(source, shared_store())(asset, first)
    copier(source, shared_store())(asset, second)
    assert first.stat().st_ino == second.stat().st_ino != asset.stat().st_ino
    shutil.rmtree(source)
    shutil.rmtree(shared_store())
    assert first.read_bytes() == second.read_bytes() == b"a" * (MIN_BYTES + 1)


def test_shared_store_rejects_a_source_tree_location(monkeypatch):
    from event_trigger.snapshot_assets import shared_store
    from event_trigger.paths import PROJECT_ROOT
    import pytest

    monkeypatch.setenv("EVENT_TRIGGER_ASSET_STORE", str(PROJECT_ROOT / "runtime-cache"))
    with pytest.raises(ValueError):
        shared_store()
