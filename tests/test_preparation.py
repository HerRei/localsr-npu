"""bounded_preparation: LocalSR's limit on every Core ML preparation (ported from LocalSR's
``tests/test_preparation.py``, 0.8.0, without its whole-engine wait guard)."""

import threading
import time

import pytest

from localsr_npu import _preparation as preparation
from localsr_npu._preparation import PreparationTimeout, bounded_preparation, busy_slot


@pytest.fixture(autouse=True)
def fast_waits(monkeypatch):
    monkeypatch.setattr(preparation, "WAIT_SLICE_SECONDS", 0.02)
    monkeypatch.setattr(preparation, "STATUS_INTERVAL_SECONDS", 0.1)
    preparation._abandoned.clear()
    yield
    preparation._abandoned.clear()


def call(work, limit=1.0, slot="test", **options):
    return bounded_preparation(
        "Preparing X", limit, work, fallback="going on", slot=slot, **options
    )


def test_returns_the_result_and_reraises_the_errors_of_the_work():
    assert call(lambda: 7) == 7
    with pytest.raises(ValueError, match="bad"):
        call(lambda: (_ for _ in ()).throw(ValueError("bad")))


def test_gives_up_at_the_limit_and_leaves_one_thread_behind():
    release = threading.Event()
    started = time.monotonic()
    with pytest.raises(PreparationTimeout):
        call(release.wait, limit=0.2)
    assert time.monotonic() - started < 1.0
    assert busy_slot("test")
    # A second compile is not started on top of the first.
    began = time.monotonic()
    with pytest.raises(PreparationTimeout) as refused:
        call(lambda: 1)
    assert refused.value.busy and time.monotonic() - began < 0.1
    release.set()
    deadline = time.monotonic() + 2
    while busy_slot("test") and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not busy_slot("test")
    assert call(lambda: 2) == 2


def test_a_shared_deadline_cuts_the_limit_short():
    release = threading.Event()
    started = time.monotonic()
    with pytest.raises(PreparationTimeout):
        call(release.wait, limit=30.0, deadline=started + 0.2)
    assert time.monotonic() - started < 1.0
    release.set()


def test_cancellation_is_seen_within_a_second_and_the_helper_is_left_to_finish():
    release, cancel = threading.Event(), threading.Event()
    threading.Timer(0.1, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(InterruptedError):
        call(release.wait, limit=30.0, cancel_event=cancel)
    assert time.monotonic() - started < 1.0
    release.set()


def test_a_cancelled_job_never_starts_the_work():
    cancel = threading.Event()
    cancel.set()
    ran = []
    with pytest.raises(InterruptedError):
        call(lambda: ran.append(1), cancel_event=cancel)
    assert not ran


def test_late_result_reaches_the_hook():
    release, seen = threading.Event(), []
    with pytest.raises(PreparationTimeout):
        call(lambda: [release.wait(), "done"][1], limit=0.1, on_late=lambda *a: seen.append(a))
    release.set()
    deadline = time.monotonic() + 2
    while not seen and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen == [("ok", "done")]


def test_status_is_repeated_with_elapsed_time_and_the_way_out():
    release, messages = threading.Event(), []

    def status(message):
        messages.append(message)
        if len(messages) == 3:
            release.set()

    call(release.wait, limit=5.0, status=status)
    assert len(messages) >= 4
    assert messages[0] == "Preparing X. 0 s so far; going on in 5 s if it is not ready."
    assert messages[-1] == ""
    assert all("going on in" in message for message in messages[:-1])


def test_the_helper_thread_is_named_for_this_package():
    release, names = threading.Event(), []

    def work():
        names.append(threading.current_thread().name)
        release.wait()

    with pytest.raises(PreparationTimeout):
        call(work, limit=0.1, slot="named")
    release.set()
    assert names == ["localsr-npu-prepare-named"]
