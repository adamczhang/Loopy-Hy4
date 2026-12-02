"""Persistent project-wide reservations and settled per-attempt spend."""
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation, ROUND_UP
import fcntl
import json

from transport import Failed

PILOT_CAP = Decimal("100")
PROJECT_CAP = Decimal("350")
RUN_CAP = Decimal("50")


def money(value):
    return Decimal(str(value))


def dollars(value):
    return money(value).quantize(Decimal("0.01"), rounding=ROUND_UP)


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate ledger field")
    return result


class Ledger:
    def __init__(self, directory, write):
        self.directory = directory
        self.path = directory / "ledger.json"
        self.marker = directory / "ledger.initialized"
        self.write = write

    @contextmanager
    def locked(self):
        try:
            lock = (self.directory / "ledger.lock").open("a")
        except OSError:
            raise Failed("Budget ledger unavailable; explicitly initialize it or restore it from backup") from None
        with lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def initialize(self):
        self.directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        with self.locked():
            if self.marker.exists() or self.path.exists() or any((self.directory / "runs").glob("*")):
                raise Failed("Budget ledger was already initialized or run history exists; restore it from backup")
            # A crash between these durable writes must leave admission closed.
            self.write(self.marker, {"version": 1})
            self.write(self.path, {})

    def read(self):
        try:
            if json.loads(self.marker.read_text(), object_pairs_hook=unique_keys) != {"version": 1}:
                raise ValueError("Invalid initialization marker")
            rows = json.loads(self.path.read_text(), object_pairs_hook=unique_keys)
            if not isinstance(rows, dict):
                raise ValueError("Invalid ledger object")
            for row in rows.values():
                if row["stage"] not in ("pilot", "full") or row["status"] not in ("reserved", "settled"):
                    raise ValueError("Invalid ledger stage or status")
                charge = money(row["charged"])
                if not charge.is_finite() or charge < 0 or (row["status"] == "reserved" and not 0 < charge <= RUN_CAP):
                    raise ValueError("Invalid ledger charge")
            return rows
        except (OSError, ValueError, KeyError, TypeError, InvalidOperation):
            raise Failed("Budget ledger missing, unreadable or invalid; restore it from backup") from None

    def read_for_admission(self):
        rows = self.read()
        try:
            for run in (self.directory / "runs").iterdir():
                if not run.is_dir():
                    continue
                state = json.loads((run / "state.json").read_text())
                if "tag_intent" in state:
                    name = json.loads((run / "lease.json").read_text())["name"]
                    if name not in rows:
                        raise ValueError("Run missing from ledger")
        except FileNotFoundError:
            if (self.directory / "runs").exists():
                raise Failed("Run history incomplete; restore the state directory from backup") from None
        except (OSError, ValueError, KeyError, TypeError):
            raise Failed("Run history disagrees with the ledger; restore state from backup") from None
        return rows

    def check(self, stage, cap, provider_usage=Decimal(0)):
        with self.locked():
            self._check(self.read_for_admission(), stage, cap, provider_usage)

    @staticmethod
    def _check(rows, stage, cap, provider_usage):
        if not 0 < cap <= RUN_CAP:
            raise Failed("Per-run cap must be positive and at most $50")
        if not provider_usage.is_finite() or provider_usage < 0:
            raise Failed("Provider month-to-date usage is invalid")

        def exposure(selected):
            settled = sum(money(row["charged"]) for row in selected if row["status"] == "settled")
            reserved = sum(money(row["charged"]) for row in selected if row["status"] == "reserved")
            # Current provider usage may include already-settled runs. Keep it as
            # a lower bound without using it to offset live reservations.
            return max(settled, provider_usage) + reserved + cap

        if exposure(rows.values()) > PROJECT_CAP:
            raise Failed("Run reservation would exceed the $350 project budget")
        if stage == "pilot" and exposure([row for row in rows.values() if row["stage"] == "pilot"]) > PILOT_CAP:
            raise Failed("Run reservation would exceed the $100 pilot budget")

    def reserve(self, name, stage, cap, provider_usage=Decimal(0)):
        with self.locked():
            rows = self.read_for_admission()
            if name in rows:
                raise Failed("Run reservation already exists")
            self._check(rows, stage, cap, provider_usage)
            rows[name] = {"stage": stage, "status": "reserved", "charged": str(cap)}
            self.write(self.path, rows)

    def settle(self, name, estimate, provider_delta, *, required=False):
        with self.locked():
            rows = self.read()
            if name not in rows:
                if required:
                    raise Failed("Budget reservation missing; restore the ledger from backup")
                return
            charge = dollars(max(estimate, provider_delta))
            rows[name].update(status="settled", charged=str(charge),
                              estimate=str(dollars(estimate)), provider_delta=str(dollars(provider_delta)))
            self.write(self.path, rows)
