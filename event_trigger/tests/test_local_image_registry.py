import hashlib, json
from event_trigger.launcher.image_registry import EpisodeImages


def test_registry_uses_only_published_causal_images_and_does_not_fabricate_ack(
    tmp_path,
):
    episode = tmp_path / "episode"
    obs = episode / "observations"
    obs.mkdir(parents=True)
    for step in (0, 5, 10):
        folder = obs / str(step)
        folder.mkdir()
        image = folder / "cam_high.png"
        image.write_bytes(b"identical recorded frame" if step < 10 else b"future")
        packet = {
            "step_id": step,
            "images": [{"camera": "cam_high", "path": str(image)}],
        }
        (folder / "observation.json").write_text(json.dumps(packet))
        if step == 5:
            (episode / "latest.json").write_text(json.dumps(packet))
    registry, current = EpisodeImages(episode).snapshot()
    assert hashlib.sha256(b"future").hexdigest() not in registry
    assert registry[hashlib.sha256(b"identical recorded frame").hexdigest()] is None
    assert current["step_id"] == 5
    assert len(current["_sampling_image_hashes"]) == 1
