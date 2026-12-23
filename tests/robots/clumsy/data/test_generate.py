import json
from pathlib import Path

import pytest

pytest.importorskip("lerobot", reason="needs the vla extra (make setup)")

from malibu_lab.robots.clumsy.config import DEFAULT_CONFIG  # noqa: E402
from malibu_lab.robots.clumsy.data.generate import (  # noqa: E402
    CONFIG_COPY_FILE,
    MANIFEST_FILE,
    GenerateArgs,
    WorkerResult,
    build_manifest,
    generate,
    git_commit,
    split_episodes,
)

CONFIG = DEFAULT_CONFIG


@pytest.mark.parametrize(
    ("total", "workers", "expected"),
    [(10, 3, [4, 3, 3]), (6, 6, [1] * 6), (2, 6, [1, 1]), (0, 4, [])],
)
def test_split_episodes(total: int, workers: int, expected: list[int]) -> None:
    assert split_episodes(total, workers) == expected


def test_build_manifest_sums_workers_and_takes_highest_seed(tmp_path: Path) -> None:
    args = GenerateArgs(out=tmp_path / "ds", episodes=5, workers=2, config=CONFIG, seed_start=10)
    # Worker 0 uses seeds 10, 12, 14, 16; worker 1 uses 11, 13.
    results = [WorkerResult(tmp_path, 3, 4, 16), WorkerResult(tmp_path, 2, 2, 13)]
    manifest = build_manifest(args, results, minutes=1.234, commit="abc")
    assert manifest["saved"] == 5
    assert manifest["attempted"] == 6
    assert manifest["success_rate"] == pytest.approx(5 / 6)
    assert manifest["max_seed_tried"] == 16
    assert manifest["seed_start"] == 10
    assert manifest["minutes"] == 1.23
    assert manifest["git_commit"] == "abc"
    json.dumps(manifest)


def test_git_commit_is_a_hash_or_none() -> None:
    commit = git_commit()
    assert commit is None or len(commit) == 40


def test_refuses_existing_output(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        generate(GenerateArgs(out=tmp_path, episodes=1, workers=1, config=CONFIG))


@pytest.mark.slow
def test_workers_merge_into_one_dataset(tmp_path: Path) -> None:
    out = tmp_path / "pick_place"
    meta = generate(GenerateArgs(out=out, episodes=4, workers=2, config=CONFIG))
    assert meta.total_episodes == 4
    assert meta.total_frames > 4 * 100
    assert not (tmp_path / "pick_place.parts").exists()
    manifest = json.loads((out / "meta" / MANIFEST_FILE).read_text())
    assert manifest["saved"] == meta.total_episodes
    assert manifest["attempted"] >= manifest["saved"]
    assert manifest["max_seed_tried"] >= manifest["attempted"] - 1
    assert (out / "meta" / CONFIG_COPY_FILE).read_text() == Path(CONFIG).read_text()
