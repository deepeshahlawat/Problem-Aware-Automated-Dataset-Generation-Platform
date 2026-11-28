"""Time-shifted features: 'previous day NO2', 'next day AQI', 'lag1 sales'.

A forecasting spec names features relative to the moment of prediction
(`prev_day_no2`, target `next_day_aqi`), while data sets record same-time values (`NO2`,
`AQI`) with a date and usually a city or station. Such a feature is not missing: it is
the base column shifted in time within each city or station. Found 2026-11-28: an AQI
problem was reported as "no trustable source" although several daily city AQI tables
existed, because no column was literally called 'prev_day_no2'.

Discovery matches the *base* name (`no2`) and records the shift; integration then
derives the value by an exact time join (the value of the same city exactly one day
earlier or later), so missing days give missing values instead of misaligned rows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional

import polars as pl

UNIT_DAYS = {"hour": 1 / 24, "day": 1, "week": 7, "month": 30, "year": 365}
_UNITS = "hour|day|week|month|year"
_PAST = "prev|previous|prior|last|preceding"
_FUTURE = "next|following|coming"
_PATTERNS = [
    # (regex, direction); 'base' group is the underlying quantity
    (rf"^(?:{_PAST})_(?P<unit>{_UNITS})s?_(?P<base>.+)$", "lag"),
    (rf"^(?P<base>.+)_(?:{_PAST})_(?P<unit>{_UNITS})s?$", "lag"),
    (r"^yesterday'?s?_(?P<base>.+)$", "lag"),
    (r"^lag_?(?P<n>\d+)_(?P<base>.+)$", "lag"),
    (r"^(?P<base>.+)_lag_?(?P<n>\d+)$", "lag"),
    (rf"^(?:{_FUTURE})_(?P<unit>{_UNITS})s?_(?P<base>.+)$", "lead"),
    (rf"^(?P<base>.+)_(?:{_FUTURE})_(?P<unit>{_UNITS})s?$", "lead"),
    (r"^tomorrow'?s?_(?P<base>.+)$", "lead"),
    (r"^lead_?(?P<n>\d+)_(?P<base>.+)$", "lead"),
]


@dataclass(frozen=True)
class Shift:
    base: str
    direction: str  # "lag" (earlier value) or "lead" (later value)
    unit: Optional[str]  # hour/day/week/month/year; None = N rows
    steps: int = 1

    def encode(self) -> str:
        return f"{self.direction}:{self.steps}:{self.unit or 'row'}"

    @staticmethod
    def decode(base: str, code: str) -> "Shift":
        d, n, u = code.split(":")
        return Shift(base, d, None if u == "row" else u, int(n))

    def describe(self) -> str:
        span = f"{self.steps} {self.unit}{'s' if self.steps > 1 else ''}" if self.unit else f"{self.steps} row(s)"
        return f"{self.base} {span} {'earlier' if self.direction == 'lag' else 'later'}"


def parse_shift(name: str) -> Optional[Shift]:
    n = name.lower()
    for pat, direction in _PATTERNS:
        m = re.match(pat, n)
        if not m:
            continue
        base = m.group("base").strip("_")
        if not base:
            continue
        g = m.groupdict()
        if g.get("n"):  # lag2_x: N rows (no calendar unit named)
            return Shift(base, direction, None, int(g["n"]))
        return Shift(base, direction, g.get("unit") or "day", 1)  # yesterday_/tomorrow_ mean one day
    return None


_TS_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%d-%m-%Y %H:%M",
               "%d-%m-%Y", "%d/%m/%Y %H:%M", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%Y-%m", "%b %Y", "%B %Y")


def parse_ts(v: Any) -> Optional[datetime]:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.replace(tzinfo=None)
    s = str(v).strip()
    if not s or len(s) < 6:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        pass
    for fmt in _TS_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


_TIME_NAMES = ("date", "time", "datetime", "timestamp", "day", "period", "month_year", "dt")


def find_time_column(columns: list[str], rows: list[dict]) -> Optional[str]:
    """The column holding the observation date/time: named like one and >= 80% parseable."""
    best = None
    for c in columns:
        low = c.lower()
        named = any(t == low or low.startswith(t) or low.endswith(t) or f"_{t}" in low or f"{t}_" in low
                    for t in _TIME_NAMES)
        vals = [r.get(c) for r in rows[:100] if r.get(c) not in (None, "")]
        if not vals:
            continue
        ok = sum(parse_ts(v) is not None for v in vals) / len(vals)
        if ok >= 0.8 and (named or best is None):
            best = c
            if named:
                return c
    return best


_GROUP_PREF = ("station", "site", "sensor", "location", "city", "district", "state", "region", "country", "store",
               "zone", "area")


def pick_group_column(columns: list[str]) -> Optional[str]:
    """The finest place/entity column: station before city before state ..."""
    for key in _GROUP_PREF:
        for c in columns:
            low = c.lower()
            if key in low and not any(t in low for t in ("id_type", "count")):
                return c
    # last resort: a bare 'name' column (e.g. a monitoring station's name)
    return next((c for c in columns if c.lower() in ("name", "station_name", "site_name", "location_name")), None)


def materialise(df: pl.DataFrame, shifts: dict[str, tuple[str, Shift]], time_col: str,
                group_col: Optional[str]) -> tuple[pl.DataFrame, dict[str, str], list[str]]:
    """Add one derived column per shifted feature.

    shifts: {feature: (source_column, Shift)}. Returns (df, {feature: new_column}, notes).
    Unit shifts are exact time joins on (group, time +/- span); row shifts use order.
    """
    notes: list[str] = []
    ts = [parse_ts(v) for v in df[time_col].to_list()]
    parsed = sum(t is not None for t in ts)
    if parsed < 0.8 * max(1, df.height):
        notes.append(f"time shift skipped: only {parsed}/{df.height} values of '{time_col}' are dates")
        return df, {}, notes
    g = group_col if group_col and group_col in df.columns else None
    work = df.with_columns(pl.Series("__ts", ts, dtype=pl.Datetime("us")),
                           (pl.col(g).cast(pl.Utf8) if g else pl.lit("all")).alias("__grp"),
                           pl.int_range(pl.len()).alias("__row"))
    out = work
    new_cols: dict[str, str] = {}
    for feature, (col, sh) in shifts.items():
        new = f"{feature}__{sh.direction}{sh.steps}{sh.unit or 'row'}__{col}"
        if sh.unit is None:
            k = sh.steps if sh.direction == "lag" else -sh.steps
            shifted = (work.sort(["__grp", "__ts"])
                       .with_columns(pl.col(col).shift(k).over("__grp").alias(new))
                       .select("__row", new))
        else:
            span = timedelta(days=UNIT_DAYS[sh.unit] * sh.steps)
            # value observed `span` earlier (lag) or later (lead) for the same group
            delta = span if sh.direction == "lag" else -span
            lookup = (work.filter(pl.col("__ts").is_not_null())
                      .select("__grp", (pl.col("__ts") + delta).alias("__ts"), pl.col(col).alias(new))
                      .unique(subset=["__grp", "__ts"], keep="first"))
            shifted = work.select("__row", "__grp", "__ts").join(lookup, on=["__grp", "__ts"], how="left") \
                .select("__row", new)
        out = out.join(shifted, on="__row", how="left")
        filled = out[new].is_not_null().sum()
        notes.append(f"{feature} = {sh.describe()} (per {g or 'whole table'}, by '{time_col}'): "
                     f"{filled:,} of {out.height:,} rows have a value")
        new_cols[feature] = new
    return out.sort("__row").drop("__ts", "__grp", "__row"), new_cols, notes
