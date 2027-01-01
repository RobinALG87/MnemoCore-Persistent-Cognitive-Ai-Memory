"""Which time zone "today" and plain dates belong to for the person who asks."""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone, tzinfo
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse

TIMEZONE_ENV = "MNEMOCORE_TIMEZONE"


class _SystemZone(tzinfo):
    """The time zone of this computer, with its changes to daylight-saving time.

    ``datetime.now().astimezone()`` gives the offset of this moment alone, which is
    an hour wrong for a date on the other side of such a change.
    """

    def utcoffset(self, moment: datetime | None) -> timedelta:
        if moment is not None:
            try:
                offset = moment.replace(tzinfo=None).astimezone().utcoffset()
                if offset is not None:
                    return offset
            except (OSError, OverflowError, ValueError):
                pass  # Windows knows no local time before 1970.
        return timedelta(seconds=-time.timezone)

    def dst(self, moment: datetime | None) -> timedelta | None:
        return None

    def tzname(self, moment: datetime | None) -> str:
        return "local"

    def fromutc(self, moment: datetime) -> datetime:
        try:
            there = moment.replace(tzinfo=timezone.utc).astimezone()
        except (OSError, OverflowError, ValueError):
            return moment + timedelta(seconds=-time.timezone)
        here = there.replace(tzinfo=self)
        # An hour that the clock shows twice: this is the second time.
        return here if here.utcoffset() == there.utcoffset() else here.replace(fold=1)

    def __repr__(self) -> str:
        return "local"

    __str__ = __repr__


SYSTEM_ZONE = _SystemZone()


def add_timezone_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--timezone",
        metavar="NAME",
        default=None,
        help=(
            "Where 'today' and dates without a time zone are counted and shown: a name "
            f"such as Europe/Stockholm, 'local' or 'UTC' (default: {TIMEZONE_ENV}, "
            "else local)."
        ),
    )


def resolve_timezone(option: str | None) -> tzinfo:
    """Return the zone that ``--timezone``, ``MNEMOCORE_TIMEZONE`` or the system names.

    Raises ``ValueError`` for a name that is not known here.
    """
    name = option if option is not None else os.environ.get(TIMEZONE_ENV) or None
    if name is None or name.casefold() == "local":
        return SYSTEM_ZONE
    if name.upper() == "UTC":
        return timezone.utc
    from zoneinfo import ZoneInfo, available_timezones

    try:
        return ZoneInfo(name)
    except (KeyError, OSError, ValueError):  # Not found, a folder, or a path.
        pass
    source = "--timezone" if option is not None else TIMEZONE_ENV
    if not available_timezones():
        raise ValueError(
            f"{source} names {name!r}, but this computer has no time zone database, so "
            "only 'local' and 'UTC' work. 'pip install tzdata' adds one."
        )
    raise ValueError(
        f"{source} names an unknown time zone: {name!r}. Use a name such as "
        "Europe/Stockholm, or 'local' or 'UTC'."
    )


def in_zone(moment: datetime, zone: tzinfo) -> datetime:
    """Return *moment* on the clock of *zone*, or in UTC where the calendar ends.

    "For ever" is often written as the last second of the year 9999, which east of
    UTC would be in the year 10000.
    """
    try:
        return moment.astimezone(zone)
    except OverflowError:
        return moment.astimezone(timezone.utc)


def zone_label(zone: tzinfo) -> str:
    """Return a name for *zone* that says which days and times are meant."""
    if zone is not SYSTEM_ZONE:
        return str(zone)
    offset = f"{datetime.now(zone):%z}"  # "local" alone would say nothing.
    return f"local{offset[:3]}:{offset[3:5]}"


def zoned_text(moment: datetime, zone: tzinfo, unit: str) -> str:
    """Write *moment* in *zone*, without an offset where :func:`zone_label` gives it."""
    there = in_zone(moment, zone)
    if there.tzinfo is timezone.utc:
        return there.isoformat(timespec=unit).replace("+00:00", "Z")
    if zone is SYSTEM_ZONE and there.utcoffset() != datetime.now(zone).utcoffset():
        return there.isoformat(timespec=unit)
    if there.utcoffset() != there.replace(fold=1 - there.fold).utcoffset():
        return there.isoformat(timespec=unit)  # The clock shows this hour twice.
    return there.replace(tzinfo=None).isoformat(timespec=unit)
