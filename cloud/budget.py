"""Persistent project-wide reservations and settled per-attempt spend."""
from contextlib import contextmanager
from decimal import Decimal, ROUND_UP
import fcntl
import json
import os

from transport import Failed

PILOT_CAP = Decimal("100")
PROJECT_CAP = Decimal("350")
RUN_CAP = Decimal("50")


def money(value):
    return Decimal(str(value))


def dollars(value):
    return money(value).quantize(Decimal("0.01"), rounding=ROUND_UP)


class Ledger:
    def __init__(self, directory, write):
        self.directory = directory
        self.path = directory / "ledger.json"
        self.write = write

    @contextmanager
    def locked(self):
        with (self.directory / "ledger.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rows = json.loads(self.path.read_text()) if self.path.exists() else {}
            yield rows

    def check(self, stage, cap):
        with self.locked() as rows:
            self._check(rows, stage, cap)

    @staticmethod
    def _check(rows, stage, cap):
        if not 0 < cap <= RUN_CAP:
            raise Failed("Per-run cap must be positive and at most $50")
        total = sum(money(row["charged"]) for row in rows.values())
        pilot = sum(money(row["charged"]) for row in rows.values() if row["stage"] == "pilot")
        if total + cap > PROJECT_CAP:
            raise Failed("Run reservation would exceed the $350 project budget")
        if stage == "pilot" and pilot + cap > PILOT_CAP:
            raise Failed("Run reservation would exceed the $100 pilot budget")

    def reserve(self, name, stage, cap):
        with self.locked() as rows:
            if name in rows:
                raise Failed("Run reservation already exists")
            self._check(rows, stage, cap)
            rows[name] = {"stage": stage, "status": "reserved", "charged": str(cap)}
            self.write(self.path, rows)

    def settle(self, name, estimate, provider_delta):
        with self.locked() as rows:
            if name in rows:
                charge = dollars(max(estimate, provider_delta))
                rows[name].update(status="settled", charged=str(charge),
                                  estimate=str(dollars(estimate)),
                                  provider_delta=str(dollars(provider_delta)))
                self.write(self.path, rows)
