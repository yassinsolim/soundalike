import numpy as np

from soundalike.anysong import warm


def test_the_most_popular_ids_come_first_and_ties_keep_file_order(tmp_path):
    np.savez(tmp_path / "pop.npz", ids=np.array([10, 20, 30, 40, 50]),
             rank=np.array([5.0, 9.0, 9.0, 1.0, 7.0], np.float32))
    assert warm.popular_ids(tmp_path / "pop.npz", 4) == [20, 30, 50, 10]


class Clock:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def run(answers, per_min=15, search_secs=3.0, songs=None):
    clock = Clock()
    asked = []

    def ask(track_id):
        asked.append(track_id)
        status, body, retry = answers[len(asked) - 1]
        clock.now += search_secs if status == 200 and body and not body.get("cached") else 0.05
        return status, body, retry

    logs = []
    done = warm.warm(range(1, (songs or len(answers)) + 1), per_min, ask, clock.sleep, lambda: clock.now, logs.append)
    return done, asked, clock.slept, logs


FRESH, CACHED = (200, {"ok": True, "cached": False}, None), (200, {"ok": True, "cached": True}, None)


def test_only_searched_songs_spend_the_budget():
    done, _, slept, _ = run([FRESH, CACHED, CACHED, FRESH])
    assert done == {"warmed": 2, "cached": 2, "failed": 0, "refused": 0}
    # a search of 3 s in a 4 s slot (15 a minute) leaves 1 s to wait; cached answers wait for nothing
    assert slept == [1.0, 1.0]


def test_a_refused_or_busy_answer_is_waited_out_once_and_asked_again():
    done, asked, slept, _ = run([(429, None, 7.0), FRESH, (503, None, None), CACHED], songs=2)
    assert asked == [1, 1, 2, 2]
    assert done["warmed"] == 1 and done["cached"] == 1
    assert slept[0] == 7.0 and 5.0 in slept


def test_songs_the_service_does_not_know_do_not_stop_the_run_but_a_sick_service_does():
    done, asked, _, logs = run([(404, None, None)] * 5 + [FRESH])
    assert done["refused"] == 5 and done["warmed"] == 1 and len(asked) == 6
    done, asked, _, logs = run([(502, None, None)] * 6)
    assert done["failed"] == 3 and len(asked) == 3 and "stopping" in logs[-1]
