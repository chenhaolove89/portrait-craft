"""Test the source camera hang observer without a Mac."""

from pathlib import Path


def test_camera_watch_only_reports_known_python_sites(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from apple_camera_trace import _calls

    raw = """Timeout (0:00:15)!
Thread 0x1abc (most recent call first):
  File "/Users/private/person/portrait_craft/ai_runtime/manager.py", line 512 in refresh_hardware
  File "/Users/private/person/portrait_craft/api/app.py", line 1217 in get_system_acceleration
  File "/Users/private/foreign.py", line 1 in secrets
Thread 0xabc (most recent call first):
  File "/Users/private/portrait_craft/core/preview_cache.py", line 141 in preview
  File "/Users/private/env/threading.py", line 22 in _acquire_restore
Thread 0x111 (most recent call first):
  File "/Users/private/foreign.py", line 1 in ignored
Timeout (0:00:15)!
Thread 0x1122 (most recent call first):
  File "/Users/private/env/portrait_craft/ai_runtime/mlx_provider.py", line 420 in run
"""
    assert _calls(raw) == [
        [["manager.refresh_hardware@512", "app.get_system_acceleration@1217"],
         ["preview_cache.preview@141", "threading._acquire_restore@22"]],
        [["mlx_provider.run@420"]],
    ]
    assert _calls("") == []
