"""Recurrence advancement helper shared by Calendar and Reminders."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from dateutil.relativedelta import relativedelta

from notes_core.models import RecurrenceRule, parse_iso_utc


def next_occurrence(after_iso: str, rule: RecurrenceRule) -> datetime | None:
    """Compute the next UTC occurrence strictly after `after_iso`, or None past `until`."""
    current = parse_iso_utc(after_iso)
    until = parse_iso_utc(rule.until) if rule.until else None

    if rule.freq == "daily":
        candidate = current + timedelta(days=rule.interval)
    elif rule.freq == "weekly":
        if rule.byweekday:
            allowed = sorted({d % 7 for d in rule.byweekday})
            candidate = _next_weekday(current, allowed, rule.interval)
        else:
            candidate = current + timedelta(weeks=rule.interval)
    elif rule.freq == "monthly":
        candidate = current + relativedelta(months=rule.interval)
    elif rule.freq == "yearly":
        candidate = current + relativedelta(years=rule.interval)
    else:  # pragma: no cover - guarded by Literal
        raise ValueError(f"Unsupported recurrence frequency: {rule.freq}")

    candidate = candidate.astimezone(UTC)
    if until is not None and candidate > until:
        return None
    return candidate


def _next_weekday(current: datetime, allowed: list[int], interval_weeks: int) -> datetime:
    # Look for a remaining allowed weekday in the same week first
    for day in allowed:
        if day > current.weekday():
            return current + timedelta(days=day - current.weekday())
    # Otherwise jump to the first allowed weekday after interval_weeks
    days_to_next_monday = (7 - current.weekday()) + 7 * (interval_weeks - 1)
    next_week_start = current + timedelta(days=days_to_next_monday)
    return next_week_start + timedelta(days=allowed[0])
