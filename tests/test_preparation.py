"""bounded_preparation: LocalSR's limit on every Core ML preparation (ported from LocalSR's
``tests/test_preparation.py``, 0.8.0, without its whole-engine wait guard)."""

import ctypes
import threading
import time
from unittest.mock import MagicMock
from unittest.mock import call as mock_call

import pytest

from localsr_npu import _child as child_mod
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


def test_windows_job_struct_layouts():
    wide = ctypes.sizeof(ctypes.c_size_t) == 8
    assert ctypes.sizeof(child_mod._BasicLimits) == (64 if wide else 48)
    assert child_mod._BasicLimits.LimitFlags.offset == 16
    assert ctypes.sizeof(child_mod._ExtendedLimits) == (144 if wide else 112)
    assert child_mod._ExtendedLimits.IoInfo.offset == (64 if wide else 48)
    assert ctypes.sizeof(child_mod._BasicAccounting) == 48
    assert child_mod._BasicAccounting.ActiveProcesses.offset == 40
    pid_list = type(child_mod._process_id_list(1))
    assert pid_list.NumberOfAssignedProcesses.offset == 0
    assert pid_list.NumberOfProcessIdsInList.offset == 4
    assert pid_list.ProcessIdList.offset == 8
    assert ctypes.sizeof(pid_list) == (16 if wide else 12)


def test_windows_track_accepts_fake_popen_without_handle(monkeypatch):
    kernel = MagicMock()
    monkeypatch.setattr(child_mod, "_is_windows", lambda: True)
    monkeypatch.setattr(child_mod, "_windows_kernel32", lambda: kernel)

    class FakeChild:
        def __init__(self):
            self.pid = 424242
            self.terminated = False

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    fake = FakeChild()
    child_mod.track_child(fake)
    kernel.CreateJobObjectW.assert_not_called()
    child_mod.stop_child(fake)
    assert fake.terminated is True


def test_windows_job_waits_for_member_handles_and_retries_more_data(monkeypatch):
    kernel = MagicMock()
    handle = 0x999
    kernel.CreateJobObjectW.return_value = handle
    kernel.SetInformationJobObject.return_value = 1
    kernel.AssignProcessToJobObject.return_value = 1
    kernel.TerminateJobObject.return_value = 1
    kernel.OpenProcess.side_effect = [0xA1, 0xA2]
    kernel.WaitForSingleObject.return_value = 0

    active = iter([2, 0])
    pid_list_calls = 0
    last_error = [0]

    monkeypatch.setattr(child_mod, "_is_windows", lambda: True)
    monkeypatch.setattr(child_mod, "_windows_kernel32", lambda: kernel)
    monkeypatch.setattr(
        ctypes, "set_last_error", lambda code: last_error.__setitem__(0, code), raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: last_error[0], raising=False)

    def query(job, kind, data, size, length):
        nonlocal pid_list_calls
        assert (job, length) == (handle, None)
        if kind == 1:
            info = ctypes.cast(data, ctypes.POINTER(child_mod._BasicAccounting)).contents
            info.ActiveProcesses = next(active)
            return 1
        assert kind == 3
        pid_list_calls += 1
        if pid_list_calls == 1:
            small = ctypes.cast(data, ctypes.POINTER(type(child_mod._process_id_list(16)))).contents
            small.NumberOfAssignedProcesses = 20
            small.NumberOfProcessIdsInList = 16
            last_error[0] = 234  # ERROR_MORE_DATA
            return 0
        assert size >= ctypes.sizeof(child_mod._process_id_list(24))
        large = ctypes.cast(data, ctypes.POINTER(type(child_mod._process_id_list(24)))).contents
        large.NumberOfAssignedProcesses = 2
        large.NumberOfProcessIdsInList = 2
        large.ProcessIdList[0] = 456
        large.ProcessIdList[1] = 789
        return 1

    kernel.QueryInformationJobObject.side_effect = query

    class WinChild:
        _handle = 0x1234
        pid = 456

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    proc = WinChild()
    child_mod.track_child(proc)
    child_mod.stop_child(proc, grace=1.0)

    assert pid_list_calls == 2
    assert kernel.OpenProcess.call_args_list == [
        mock_call(0x00100000, False, 456),
        mock_call(0x00100000, False, 789),
    ]
    names = [name for name, *_ in kernel.method_calls]
    term_idx = names.index("TerminateJobObject")
    wait_indices = [i for i, name in enumerate(names) if name == "WaitForSingleObject"]
    assert len(wait_indices) == 2 and all(i > term_idx for i in wait_indices)
    assert kernel.CloseHandle.call_args_list == [
        mock_call(0xA1),
        mock_call(0xA2),
        mock_call(handle),
    ]
