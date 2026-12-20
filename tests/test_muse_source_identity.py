from types import SimpleNamespace

from tools.muse_glimmer.prepare import _stat_id


def state(ctime=99, **updates):
    fields = dict(st_dev=20, st_ino=40, st_size=123, st_mtime_ns=90,
                  st_ctime_ns=ctime, st_birthtime_ns=12)
    return SimpleNamespace(**(fields | updates))


def test_windows_compares_the_same_explicit_creation_basis_across_handles():
    assert _stat_id(state(12), windows=True) == _stat_id(state(99), windows=True)
    for change in (dict(st_dev=21), dict(st_ino=41), dict(st_size=124),
                   dict(st_mtime_ns=91), dict(st_birthtime_ns=13)):
        assert _stat_id(state(), windows=True) != _stat_id(state(**change), windows=True)


def test_unix_and_older_windows_keep_the_previous_identity_rule():
    assert _stat_id(state(12), windows=False) != _stat_id(state(99), windows=False)
    old = state()
    del old.st_birthtime_ns
    assert _stat_id(old, windows=True)[-1] == old.st_ctime_ns
