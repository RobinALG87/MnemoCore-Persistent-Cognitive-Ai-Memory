"""Offline gate for what the recall hook shows and when it stays silent: few logs."""

from __future__ import annotations

from benchmarks import recall_hook_eval as bench
from benchmarks.changed_values_eval import WORLDS


def test_the_same_number_gives_the_same_log() -> None:
    world = WORLDS["dev"]
    assert bench.build_log(world, 1) == bench.build_log(world, 1)
    assert bench.build_log(world, 1) != bench.build_log(world, 2)


def test_every_asked_setting_has_one_note_that_settles_it() -> None:
    for world in (*WORLDS.values(), bench.SWEDISH):
        notes, prompts = bench.build_log(world, 0)
        settles = [note.settles for note in notes if note.settles]
        assert len(set(settles)) == len(settles)
        asked = {thing for prompt in prompts for thing in prompt.asked}
        assert len(asked) == bench.ASKED and asked <= set(settles)
        assert {prompt.kind for prompt in prompts} == {*bench.KINDS} - {"swedish"}


def test_the_hook_stays_as_good_as_when_it_was_measured() -> None:
    result = bench.evaluate(logs=3)

    # Measured: 1.0 for all English kinds, 0.844 in Swedish and 0.022 false (with all
    # twelve logs 0.875 to 1.0, 0.805 and 0.013). Where code is not searched, "pointed"
    # is 0.0 and the other English kinds stay as they are.
    newest = result["newest"]
    assert (result["asked"], result["unrelated"]) == (96, 92)
    assert min(newest[kind] for kind in bench.KINDS if kind != "swedish") >= 0.85
    assert newest["swedish"] >= 0.75
    assert result["false"] <= 0.05
    assert 0 < result["chars"] <= 2_500
