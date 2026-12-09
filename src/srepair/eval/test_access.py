"""Logged test-entry context; a record of intent, not approval to open sealed data.

Callers must already have a frozen, authorized test plan. Synthetic rehearsal
uses an isolated log and an explicit marker without changing test semantics.
"""
from dataclasses import dataclass
from pathlib import Path

from . import run_log


@dataclass(frozen=True)
class LoggedTestAccess:
    objects: Path
    entry: dict

    def require_root(self, objects):
        if Path(objects).resolve() != self.objects:
            raise ValueError('Logged test context belongs to a different object root')

    def validate_meta(self, meta):
        synthetic = self.entry['extra']['synthetic_test']
        if synthetic and meta.get('synthetic_test') is not True:
            raise ValueError('Synthetic rehearsal may only open explicitly marked synthetic object arrays')
        if not synthetic and meta.get('synthetic_test') is True:
            raise ValueError('Synthetic object arrays require --synthetic-test; cannot label them final-test evidence')


def require_test_access(objects, access):
    if not isinstance(access, LoggedTestAccess):
        raise ValueError('Test access requires a descriptive --test-reason and a recorded test run')
    access.require_root(objects)


def log_test_access(objects, reason, config, *, log_path=None, synthetic=False):
    """Append durably before discovery/array loading; propagate logging failure."""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('Test requires a frozen configuration and a descriptive --test-reason')
    if synthetic and log_path is None:
        raise ValueError('--synthetic-test requires an isolated --run-log')
    root = Path(objects).resolve()
    entry = run_log.log_test_run(reason, config, extra={
        'entry_point': config['entry_point'], 'objects_root': str(root),
        'synthetic_test': bool(synthetic), 'no_retuning': True,
        'scope': 'synthetic rehearsal; not final-test evidence' if synthetic else 'frozen test execution',
    }, log_path=log_path)
    return LoggedTestAccess(root, entry)
