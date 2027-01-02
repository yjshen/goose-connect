"""JSON observations and HiveResult comparison, independent of the PySpark client."""

from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
import functools
import json
import math
import re
import struct
from zoneinfo import ZoneInfo, available_timezones

from extract import ANSI, identifier, single_row, tokens

CLASSES = ("equal", "equivalent-error", "plan", "D8", "B-verified", "B-unverifiable", "error-class", "mismatch", "unsupported-type")
REJECTION = re.compile(r"(?:U|D\d+)-[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*")
SCALARS = {"void", "boolean", "tinyint", "smallint", "int", "bigint", "float", "double",
           "string", "binary", "date", "timestamp", "timestamp_ntz"}
# `StringType.typeName` of an explicitly collated string, e.g. `string collate sr_Cyrl_SRB_CI`.
COLLATED_STRING_RE = re.compile(r"string collate [A-Za-z][A-Za-z0-9_]*")
YM_INTERVAL_TYPES = {
    "interval year",
    "interval month",
    "interval year to month",
}
DT_INTERVAL_TYPES = {
    "interval day",
    "interval hour",
    "interval minute",
    "interval second",
    "interval day to hour",
    "interval day to minute",
    "interval day to second",
    "interval hour to minute",
    "interval hour to second",
    "interval minute to second",
}
TIME_TYPE_RE = re.compile(r"time\(([0-9])\)")
MICROS_PER_SECOND = 1_000_000
MICROS_PER_MINUTE = 60 * MICROS_PER_SECOND
MICROS_PER_HOUR = 60 * MICROS_PER_MINUTE
MICROS_PER_DAY = 24 * MICROS_PER_HOUR
NANOS_PER_DAY = 86_400_000_000_000
SECONDS_PER_DAY = 86_400
DAYS_PER_400_YEARS = 146_097  # A whole number of weeks: the Gregorian calendar repeats.
SECONDS_PER_400_YEARS = DAYS_PER_400_YEARS * SECONDS_PER_DAY
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# Instants whose local time Python datetime can represent in any zone.
SAFE_SECONDS = ((datetime(2, 1, 1, tzinfo=timezone.utc) - EPOCH) // timedelta(seconds=1),
                (datetime(9998, 1, 1, tzinfo=timezone.utc) - EPOCH) // timedelta(seconds=1))
TIME_ZONE = "spark.sql.session.timeZone"
SESSION_ZONE = "America/Los_Angeles"  # SparkTestSuite's JVM default zone.
# java.time.ZoneOffset.of: +h, +hh, +hhmm, +hh:mm, +hhmmss, +hh:mm:ss.
OFFSET_ZONE = re.compile(r"([+-])([0-9][0-9]?|[0-9][0-9](:?)[0-9][0-9](?:\3[0-9][0-9])?)")  # ASCII, as in Java.
# JDK 17 ZoneId.SHORT_IDS, as in src/spark_kernels/cast.rs. EST, MST and HST are fixed
# offsets in Java, while tzdata 2024b links them to Panama, Phoenix and Honolulu.
SHORT_IDS = {
    "ACT": "Australia/Darwin", "AET": "Australia/Sydney", "AGT": "America/Argentina/Buenos_Aires",
    "ART": "Africa/Cairo", "AST": "America/Anchorage", "BET": "America/Sao_Paulo", "BST": "Asia/Dhaka",
    "CAT": "Africa/Harare", "CNT": "America/St_Johns", "CST": "America/Chicago", "CTT": "Asia/Shanghai",
    "EAT": "Africa/Addis_Ababa", "ECT": "Europe/Paris", "IET": "America/Indiana/Indianapolis",
    "IST": "Asia/Kolkata", "JST": "Asia/Tokyo", "MIT": "Pacific/Apia", "NET": "Asia/Yerevan",
    "NST": "Pacific/Auckland", "PLT": "Asia/Karachi", "PNT": "America/Phoenix", "PRT": "America/Puerto_Rico",
    "PST": "America/Los_Angeles", "SST": "Pacific/Guadalcanal", "VST": "Asia/Ho_Chi_Minh",
    "EST": "-05:00", "MST": "-07:00", "HST": "-10:00",
}
# Seeded draws whose Spark value depends on the test session's partition layout
# (`VALUES` split over two local cores) or the draw position: field, row count, domain.
SEEDED_GOLDENS = {
    "g_predicate_functions_82": (("between(rand(123), 0.1, 0.2)", "boolean", False), 1,
                                 lambda v: type(v) is bool),
    "g_predicate_functions_88": (("(NOT between(rand(123), 0.1, 0.2))", "boolean", False), 1,
                                 lambda v: type(v) is bool),
    "g_random_26": (("result", "int", False), 3, lambda v: type(v) is int and 10 <= v < 20),
    "g_random_61": (("result", "string", False), 3,
                    lambda v: type(v) is str and re.fullmatch("[0-9a-zA-Z]{10}", v) is not None),
}
# Seeded single-row draws Connect reproduces bit for bit: the exact field and IEEE value.
EXACT_GOLDENS = {"g_random_1": (["rand(0)", "double", False], 0.7604953758285915)}
STRICT_ERROR_PARAMS = {"ansiConfig", "config", "sourceType", "targetType", "inputType", "paramIndex"}


def encode(value):
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    if isinstance(value, dict):
        return {"map": [[encode(k), encode(v)] for k, v in value.items()]}
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, datetime):
        raise ValueError("timestamps have no zone here; decode them from Arrow")
    if isinstance(value, date):
        return {"date_days": (value - date(1970, 1, 1)).days}
    if isinstance(value, time):
        nanos = ((value.hour * 3600 + value.minute * 60 + value.second) * 1_000_000 + value.microsecond) * 1000
        return {"time_ns": nanos}
    if isinstance(value, timedelta):
        micros = (value.days * 86_400 + value.seconds) * 1_000_000 + value.microseconds
        return {"dt_interval": micros}
    if isinstance(value, (bytes, bytearray)):
        return {"binary": value.hex()}
    return value


def order_keys(query, fields):
    """Resolve top-level projected ORDER BY keys. Unknown expressions require exact order."""
    depth = 0
    words = list(tokens(query))
    for i, word in enumerate(words):
        if not depth and words[i:i + 2] == ["order", "by"]:
            break
        depth += (word == "(") - (word == ")")
    else:
        return None
    names = [field[0].lower() for field in fields]
    keys = []
    i += 2
    while i < len(words):
        token = identifier(words[i])
        if token.isdigit() and 0 < int(token) <= len(fields):
            keys.append(int(token) - 1)
        elif names.count(token) == 1:
            keys.append(names.index(token))
        else:
            return []
        i += 1
        if words[i:i+1] in (["asc"], ["desc"]):
            i += 1
        if words[i:i+2] in (["nulls", "first"], ["nulls", "last"]):
            i += 2
        if i == len(words) or words[i] in ("limit", "offset", ";"):
            return keys
        if words[i] != ",":
            return []
        i += 1
    return []


def ordered(query):
    return order_keys(query, []) is not None


def split_top_level(text, sep=","):
    parts = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


def parse_type(typ):
    if typ.startswith("array<") and typ.endswith(">"):
        return ("array", parse_type(typ[6:-1]))
    if typ.startswith("map<") and typ.endswith(">"):
        kv = split_top_level(typ[4:-1], ",")
        if len(kv) == 2:
            return ("map", parse_type(kv[0]), parse_type(kv[1]))
    if typ.startswith("struct<") and typ.endswith(">"):
        inner = typ[7:-1]
        if not inner:
            return ("struct", [])
        fields = []
        for item in split_top_level(inner, ","):
            colon = item.find(":")
            if colon == -1:
                return ("scalar", typ)
            fields.append((item[:colon], parse_type(item[colon + 1:])))
        return ("struct", fields)
    return ("scalar", typ)


def is_string(typ):
    return typ == "string" or bool(COLLATED_STRING_RE.fullmatch(typ))


def type_supported(parsed):
    kind = parsed[0]
    if kind == "scalar":
        t = parsed[1]
        return (
            t in SCALARS
            or is_string(t)
            or t == "interval"
            or t in YM_INTERVAL_TYPES
            or t in DT_INTERVAL_TYPES
            or bool(TIME_TYPE_RE.fullmatch(t))
            or bool(re.fullmatch(r"decimal\(\d+,-?\d+\)", t))
        )
    if kind == "array":
        return type_supported(parsed[1])
    if kind == "map":
        return type_supported(parsed[1]) and type_supported(parsed[2])
    if kind == "struct":
        return all(type_supported(ft) for _, ft in parsed[1])
    return False


def has_scalar(parsed, scalar):
    if parsed[0] == "scalar":
        return parsed[1] == scalar
    if parsed[0] == "struct":
        return any(has_scalar(ft, scalar) for _, ft in parsed[1])
    return any(has_scalar(p, scalar) for p in parsed[1:])


def has_raw(parsed):
    return any(has_scalar(parsed, s) for s in RAW)


def format_type(parsed):
    kind = parsed[0]
    if kind == "scalar":
        return parsed[1]
    if kind == "array":
        return f"array<{format_type(parsed[1])}>"
    if kind == "map":
        return f"map<{format_type(parsed[1])},{format_type(parsed[2])}>"
    if kind == "struct":
        return "struct<" + ",".join(f"{n}:{format_type(ft)}" for n, ft in parsed[1]) + ">"
    return str(parsed)


def hive_map_key(key_str, k_parsed):
    if k_parsed[0] == "scalar":
        kt = k_parsed[1]
        if is_string(kt):
            return '"' + key_str + '"'
        if kt == "boolean":
            return key_str.lower()
        return key_str
    return key_str


def format_ym_interval(months, typ):
    """Exact Spark 4.3.0 HiveResult formatting for YearMonthIntervalType (HiveResult.scala:150-154)."""
    if type(months) is not int or not (-(1 << 31) <= months < (1 << 31)):
        raise ValueError(f"invalid ym_interval months: {months!r}")
    if typ == "interval year":
        trunc = (abs(months) // 12) * 12
        months = -trunc if months < 0 else trunc
    sign = "-" if months < 0 else ""
    abs_m = abs(months)
    return f"{sign}{abs_m // 12}-{abs_m % 12}"


def format_dt_interval(micros, typ):
    """Exact Spark 4.3.0 HiveResult formatting for DayTimeIntervalType (HiveResult.scala:155-161)."""
    if type(micros) is not int or not (-(1 << 63) <= micros < (1 << 63)):
        raise ValueError(f"invalid dt_interval micros: {micros!r}")
    end_field = typ.rsplit(" ", 1)[-1]
    unit = {
        "day": MICROS_PER_DAY,
        "hour": MICROS_PER_HOUR,
        "minute": MICROS_PER_MINUTE,
        "second": 1,
    }[end_field]
    if unit > 1:
        trunc = (abs(micros) // unit) * unit
        micros = -trunc if micros < 0 else trunc
    sign = "-" if micros < 0 else ""
    rest = abs(micros)
    seconds_with_frac = rest % MICROS_PER_MINUTE
    rest //= MICROS_PER_MINUTE
    minutes = rest % 60
    rest //= 60
    hours = rest % 24
    days = rest // 24
    seconds = seconds_with_frac // MICROS_PER_SECOND
    nanos = (seconds_with_frac % MICROS_PER_SECOND) * 1000
    return f"{sign}{days} {hours:02d}:{minutes:02d}:{seconds:02d}.{nanos:09d}"


def format_calendar_interval(months, days, micros):
    """Exact Spark 4.3.0 CalendarInterval.toString (CalendarInterval.java:80-107)."""
    if not (type(months) is int and type(days) is int and type(micros) is int
            and -(1 << 31) <= months < (1 << 31) and -(1 << 31) <= days < (1 << 31)
            and -(1 << 63) <= micros < (1 << 63)):
        raise ValueError(f"invalid calendar_interval: {(months, days, micros)!r}")
    if not (months or days or micros):
        return "0 seconds"

    def div(a, b):  # Java division and remainder truncate toward zero.
        q = abs(a) // b
        return (-q if a < 0 else q), (-(abs(a) % b) if a < 0 else a % b)

    years, months = div(months, 12)
    hours, rest = div(micros, MICROS_PER_HOUR)
    minutes, rest = div(rest, MICROS_PER_MINUTE)
    parts = [f"{v} {unit}" for v, unit in ((years, "years"), (months, "months"), (days, "days"),
                                           (hours, "hours"), (minutes, "minutes")) if v]
    if rest:
        # BigDecimal.valueOf(rest, 6).stripTrailingZeros().toPlainString().
        whole, frac = divmod(abs(rest), MICROS_PER_SECOND)
        text = f"{whole}.{frac:06d}".rstrip("0").rstrip(".") if frac else str(whole)
        parts.append(f"{'-' if rest < 0 else ''}{text} seconds")
    return " ".join(parts)


def format_time_ns(nanos):
    """Exact Spark 4.3.0 HiveResult (FractionTimeFormatter) formatting for TimeType."""
    if type(nanos) is not int or not (0 <= nanos < NANOS_PER_DAY):
        raise ValueError(f"invalid time_ns: {nanos!r}")
    total_secs, frac_ns = divmod(nanos, 1_000_000_000)
    hours, rem = divmod(total_secs, 3600)
    minutes, seconds = divmod(rem, 60)
    base = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    if frac_ns == 0:
        return base
    frac = f"{frac_ns:09d}".rstrip("0")
    return f"{base}.{frac}"


def format_date(days):
    """Spark 4.3.0 HiveResult DATE text: proleptic Gregorian ISO_LOCAL_DATE.

    Years beyond 9999 carry '+', negative years a sign and four digits.
    """
    eras, rest = divmod(days, DAYS_PER_400_YEARS)
    day = date(1970, 1, 1) + timedelta(days=rest)
    year = day.year + 400 * eras
    text = f"-{-year:04d}" if year < 0 else f"+{year}" if year > 9999 else f"{year:04d}"
    return f"{text}-{day.month:02d}-{day.day:02d}"


def session_zone(conf):
    return conf.get(TIME_ZONE, SESSION_ZONE)


@functools.cache
def zone_info(name):
    """Spark 4.3.0 SparkDateTimeUtils.getZoneId: ZoneId.of(id, SHORT_IDS) after rewriting
    the pre-3.0 (+|-)h: and (+|-)hh:m offsets. Region rules come from Python's tzdb."""
    name = re.sub(r"([+-])([0-9]):", r"\g<1>0\2:", name, count=1)
    name = re.sub(r"([+-])([0-9][0-9]):([0-9])$", r"\1\2:0\3", name, count=1)
    name = SHORT_IDS.get(name, name)
    offset = None
    if len(name) <= 1 or name[0] in "+-":
        offset = name
    elif prefix := next((p for p in ("UTC", "GMT", "UT") if name.startswith(p)), None):
        rest = name[len(prefix):]
        if not rest or rest[0] in "+-":
            offset = rest or "Z"
    if offset is None:
        if name not in available_timezones():  # Case-sensitive, as in Java.
            raise ValueError(f"unknown time zone: {name!r}")
        return ZoneInfo(name)
    if offset == "Z":
        return timezone.utc
    if not (match := OFFSET_ZONE.fullmatch(offset)):
        raise ValueError(f"invalid zone offset: {name!r}")
    digits = match[2].replace(":", "")
    hours, minutes, seconds = int(digits[:2]), int(digits[2:4] or 0), int(digits[4:] or 0)
    total = hours * 3600 + minutes * 60 + seconds
    if minutes > 59 or seconds > 59 or total > 18 * 3600:
        raise ValueError(f"zone offset out of range: {name!r}")
    return timezone(timedelta(seconds=-total if match[1] == "-" else total))


def utc_offset_seconds(seconds, zone):
    """Offset of zone at an epoch second, for any proleptic Gregorian year.

    Outside Python's year range the instant moves by whole 400-year cycles, which keeps
    the calendar and weekday: before 1883 Los Angeles has one LMT offset and after 2037
    only recurring DST rules, as in java.time ZoneRules.
    """
    low, high = SAFE_SECONDS
    if seconds < low:
        seconds += -((seconds - low) // SECONDS_PER_400_YEARS) * SECONDS_PER_400_YEARS
    elif seconds > high:
        seconds -= -((high - seconds) // SECONDS_PER_400_YEARS) * SECONDS_PER_400_YEARS
    instant = EPOCH + timedelta(seconds=seconds)
    return instant.astimezone(zone).utcoffset() // timedelta(seconds=1)


def format_timestamp(micros, zone=None):
    """Spark 4.3.0 HiveResult fraction formatter: local time in zone (None for NTZ),
    fractional seconds without trailing zeros."""
    if type(micros) is not int or not (-(1 << 63) <= micros < (1 << 63)):
        raise ValueError(f"invalid timestamp micros: {micros!r}")
    seconds, fraction = divmod(micros, MICROS_PER_SECOND)
    if zone is not None:
        seconds += utc_offset_seconds(seconds, zone_info(zone))
    days, rest = divmod(seconds, SECONDS_PER_DAY)
    hours, rest = divmod(rest, 3600)
    text = f"{format_date(days)} {hours:02d}:{rest // 60:02d}:{rest % 60:02d}"
    return f"{text}.{fraction:06d}".rstrip("0") if fraction else text


def java_utf8(data):
    """Port of JDK 17 String.decodeUTF8_UTF16 with replacement, i.e. new String(bytes, UTF_8).

    HiveResult formats BinaryType through UTF8String.toString. Java's replacement
    boundaries differ from Python's errors="replace" (surrogates, truncated tails).
    """
    out = []
    i, n = 0, len(data)

    def cont(j):
        return j < n and data[j] & 0xC0 == 0x80

    while i < n:
        b1 = data[i]
        i += 1
        if b1 < 0x80:
            out.append(chr(b1))
        elif 0xC2 <= b1 <= 0xDF:
            if i == n:
                out.append("\ufffd")
                break
            if cont(i):
                out.append(chr((b1 & 0x1F) << 6 | data[i] & 0x3F))
                i += 1
            else:
                out.append("\ufffd")
        elif 0xE0 <= b1 <= 0xEF:
            if i + 1 < n:
                bad2 = b1 == 0xE0 and data[i] & 0xE0 == 0x80 or not cont(i)
                if bad2 or not cont(i + 1):
                    out.append("\ufffd")
                    i += 0 if bad2 else 1
                else:
                    cp = (b1 & 0x0F) << 12 | (data[i] & 0x3F) << 6 | data[i + 1] & 0x3F
                    out.append("\ufffd" if 0xD800 <= cp <= 0xDFFF else chr(cp))
                    i += 2
                continue
            out.append("\ufffd")
            if i < n and (b1 == 0xE0 and data[i] & 0xE0 == 0x80 or not cont(i)):
                continue
            break
        elif 0xF0 <= b1 <= 0xF7:
            bad2 = i < n and (b1 > 0xF4 or b1 == 0xF0 and not 0x90 <= data[i] <= 0xBF
                              or b1 == 0xF4 and data[i] & 0xF0 != 0x80 or not cont(i))
            if i + 2 < n:
                cp = ((b1 & 0x07) << 18 | (data[i] & 0x3F) << 12
                      | (data[i + 1] & 0x3F) << 6 | data[i + 2] & 0x3F)
                if cont(i) and cont(i + 1) and cont(i + 2) and 0x10000 <= cp <= 0x10FFFF:
                    out.append(chr(cp))
                    i += 3
                else:
                    out.append("\ufffd")
                    i += 0 if bad2 else 1 if not cont(i + 1) else 2
                continue
            out.append("\ufffd")
            if b1 > 0xF4 or bad2:
                continue
            i += 1
            if i < n and not cont(i):
                continue
            break
        else:
            out.append("\ufffd")
    return "".join(out)


def java_order(text):
    """Scala's String ordering compares UTF-16 code units, not code points."""
    return text.encode("utf-16-be", "surrogatepass")


def hive(value, typ, nested=False, zone=None):
    """Format JSON values as in HiveResult.toHiveString, except floating point spelling.

    zone: the effective session zone every TIMESTAMP observation must carry."""
    if value is None:
        return "null" if nested else "NULL"
    parsed = parse_type(typ) if isinstance(typ, str) else typ
    kind = parsed[0]
    if kind == "array":
        if not isinstance(value, list):
            raise ValueError(f"expected list for array, got {type(value).__name__}")
        return "[" + ",".join(hive(v, parsed[1], True, zone) for v in value) + "]"
    if kind == "struct":
        fields = parsed[1]
        if not isinstance(value, list) or len(value) != len(fields):
            raise ValueError(
                f"struct width mismatch: expected {len(fields)}, got {len(value) if isinstance(value, list) else type(value).__name__}"
            )
        return "{" + ",".join(f'"{name}":{hive(v, ft, True, zone)}' for (name, ft), v in zip(fields, value)) + "}"
    if kind == "map":
        k_parsed, v_parsed = parsed[1], parsed[2]
        if isinstance(value, dict) and "map" in value and len(value) == 1 and isinstance(value["map"], list):
            pairs = value["map"]
            entries = sorted(
                (f"{hive(k, k_parsed, True, zone)}:{hive(v, v_parsed, True, zone)}"
                 for k, v in pairs),
                key=java_order,
            )
        elif isinstance(value, dict) and not has_raw(k_parsed):  # Legacy text keys lose raw identity.
            entries = sorted(
                (f"{hive_map_key(str(k), k_parsed)}:{hive(v, v_parsed, True, zone)}"
                 for k, v in value.items()),
                key=java_order,
            )
        else:
            raise ValueError(f"expected map object, got {type(value).__name__}")
        return "{" + ",".join(entries) + "}"
    scalar = parsed[1]
    if scalar in YM_INTERVAL_TYPES:
        if not (isinstance(value, dict) and set(value.keys()) == {"ym_interval"}):
            raise ValueError(f"expected ym_interval observation, got {value!r}")
        return format_ym_interval(value["ym_interval"], scalar)
    if scalar in DT_INTERVAL_TYPES:
        if not (isinstance(value, dict) and set(value.keys()) == {"dt_interval"}):
            raise ValueError(f"expected dt_interval observation, got {value!r}")
        return format_dt_interval(value["dt_interval"], scalar)
    if scalar == "interval":
        if not (isinstance(value, dict) and set(value.keys()) == {"calendar_interval"}
                and isinstance(value["calendar_interval"], list) and len(value["calendar_interval"]) == 3):
            raise ValueError(f"expected calendar_interval observation, got {value!r}")
        return format_calendar_interval(*value["calendar_interval"])
    if TIME_TYPE_RE.fullmatch(scalar):
        if not (isinstance(value, dict) and set(value.keys()) == {"time_ns"}):
            raise ValueError(f"expected time_ns observation, got {value!r}")
        return format_time_ns(value["time_ns"])
    if scalar == "date":
        if not (isinstance(value, dict) and set(value.keys()) == {"date_days"}
                and type(value["date_days"]) is int and -(1 << 31) <= value["date_days"] < (1 << 31)):
            raise ValueError(f"expected date_days observation, got {value!r}")
        return format_date(value["date_days"])
    if scalar == "timestamp":
        if not (isinstance(value, dict) and set(value.keys()) == {"timestamp_us", "zone"}
                and isinstance(value["zone"], str)):
            raise ValueError(f"expected timestamp_us observation, got {value!r}")
        if zone is not None and value["zone"] != zone:
            raise ValueError(f"timestamp observed in zone {value['zone']!r}, session zone is {zone!r}")
        return format_timestamp(value["timestamp_us"], value["zone"])
    if scalar == "timestamp_ntz":
        if not (isinstance(value, dict) and set(value.keys()) == {"timestamp_ntz_us"}):
            raise ValueError(f"expected timestamp_ntz_us observation, got {value!r}")
        return format_timestamp(value["timestamp_ntz_us"])
    if scalar == "binary":
        # Unquoted even when nested (HiveResult.toHiveStringDefault has no nested case).
        if not (isinstance(value, dict) and set(value.keys()) == {"binary"} and isinstance(value["binary"], str)
                and re.fullmatch(r"(?:[0-9a-fA-F]{2})*", value["binary"])):
            raise ValueError(f"expected binary observation, got {value!r}")
        return java_utf8(bytes.fromhex(value["binary"]))
    if is_string(scalar) and nested:
        return '"' + value + '"'
    if scalar == "boolean":
        return "true" if value else "false"
    return str(value)


RAW = {"binary": lambda v: bytes.fromhex(v["binary"]), "date": lambda v: v["date_days"],
       "timestamp": lambda v: v["timestamp_us"], "timestamp_ntz": lambda v: v["timestamp_ntz_us"]}


def exact(value, typ, zone=None):
    """Typed identity for typed references: raw bytes, epoch days and epoch micros at any depth.

    Text is lossy for binary, and depends on the zone for TIMESTAMP."""
    parsed = parse_type(typ)
    hive(value, parsed, zone=zone)  # Validates the observation shape and zone.

    def raw(v, p):
        if v is None:
            return None
        if p[0] == "array":
            return tuple(raw(x, p[1]) for x in v)
        if p[0] == "struct":
            return tuple(raw(x, ft) for (_, ft), x in zip(p[1], v))
        if p[0] == "map":
            if set(v) == {"map"} and isinstance(v["map"], list):
                items = [(raw(k, p[1]), raw(x, p[2])) for k, x in v["map"]]
            else:
                items = [(hive_map_key(str(k), p[1]), raw(x, p[2])) for k, x in v.items()]
            return tuple(sorted(items, key=repr))
        return RAW[p[1]](v) if p[1] in RAW else hive(v, p, True)

    return raw(value, parsed)


def scalar_type(typ):
    while typ.startswith("array<") and typ.endswith(">"):
        typ = typ[6:-1]
    return typ


def float_key(value, typ):
    if isinstance(value, list):
        return tuple(float_key(v, typ) for v in value)
    if value is None:
        return None
    number = float(value)
    # Compare IEEE values including signed zero, ignoring only NaN payloads.
    return "NaN" if math.isnan(number) else struct.pack(">f" if typ == "float" else ">d", number)


def cell(value, typ, reference=False, zone=None):
    if value is None:
        return None
    scalar = scalar_type(typ)
    if scalar in ("double", "float"):
        if reference and typ.startswith("array<"):
            value = json.loads(value)
        return float_key(value, scalar)
    if not reference and typ in {"tinyint", "smallint", "int", "bigint"} and type(value) is not int:
        raise ValueError("non-integral observation")
    if not reference and is_string(typ) and not isinstance(value, str):
        raise ValueError("non-string observation")
    if not reference and typ == "boolean" and type(value) is not bool:
        raise ValueError("non-boolean observation")
    return value if reference else hive(value, typ, zone=zone)


def null_literals(query, width):
    """Locate explicit 'NULL' literals in a simple SELECT list."""
    if "NULL" not in query:
        return set()
    words = iter(tokens(query, keep_strings=True))
    if next(words, None) != "select":
        return set()
    depth = 0
    items = [[]]
    for word in words:
        if not depth and word in ("from", "where", "order", "limit", "offset", ";"):
            break
        if not depth and word == ",":
            items.append([])
            continue
        depth += (word == "(") - (word == ")")
        items[-1].append(word)
    if len(items) != width:
        return set()
    def bare(item):
        # A COLLATE clause keeps the literal a string: `'NULL' COLLATE [catalog.schema.]name`.
        rest = item[1:]
        if rest[:1] == ["collate"] and len(rest) > 1:
            end = 2
            while rest[end:end + 1] == ["."] and len(rest) > end + 1:
                end += 2
            rest = rest[end:]
        return (not rest or len(rest) == 1 and re.fullmatch(r"\w+|`.*`", rest[0])
                or len(rest) == 2 and rest[0] == "as")

    return {i for i, item in enumerate(items) if item and item[0] in ("'NULL'", '"NULL"') and bare(item)}


def compare_rows(case, actual, typed=False, zone=None):
    """typed: the reference is a trusted observation (rows of values), not Hive text.
    zone: the effective session zone, by default the case's."""
    zone = zone or session_zone(case.get("conf", {}))
    fields = actual["fields"]
    if not fields or any(len(f) != 3 or not isinstance(f[0], str) or not isinstance(f[1], str)
                         or type(f[2]) is not bool for f in fields):
        raise ValueError("invalid field metadata")
    schema = "struct<" + ",".join(f"{name}:{typ}" for name, typ, _ in fields) + ">"
    if schema != actual["schema"] or "fields" in case and case["fields"] != fields:
        return "mismatch"
    if case["schema"] != schema:
        return "mismatch"
    types = [f[1] for f in fields]
    if any(not type_supported(parse_type(t)) for t in types):
        return "unsupported-type"

    # Only typed witnesses or explicit string literals can disambiguate
    # the unquoted HiveResult NULL token. Never stringify observed nulls.
    strings = null_literals(case["query"], len(fields))
    binary = {i for i, t in enumerate(types) if has_scalar(parse_type(t), "binary")}
    raw = {i for i, t in enumerate(types) if has_raw(parse_type(t))}
    rows = case["expected"]["rows"]
    if any(isinstance(row, list) != typed for row in rows):
        raise ValueError("reference rows do not match the typed flag")

    def value(i, v):
        return exact(v, types[i], zone) if typed and i in raw else cell(v, types[i], zone=zone)

    observed = []
    for row in actual["rows"]:
        if not isinstance(row, list) or len(row) != len(fields):
            raise ValueError("invalid row width")
        if any(v is None and not field[2] for v, field in zip(row, fields)):
            return "mismatch"
        try:
            observed.append(tuple(value(i, v) for i, v in enumerate(row)))
        except ValueError as e:
            if "struct width mismatch" in str(e):
                return "mismatch"
            raise
    if binary and not typed:
        # Hive text renders binary raw, so an LF inside a value is a row boundary and an
        # empty value is indistinguishable from no row. Nested binary is also unquoted:
        # [a,b] may be one value or two. Only a single-row SELECT of scalar binary has an
        # unambiguous text, and then any other observed row count is wrong.
        if any(parse_type(types[i])[0] != "scalar" for i in binary) or not single_row(case["query"]):
            return "unsupported-type"
        if len(observed) != 1:
            return "mismatch"
        rows = ["\n".join(rows)]  # Rejoin lines the extractor split when binary is not last.

    expected = []
    for row in rows:
        if typed:  # Typed reference, including literal strings and SQL nulls.
            expected.append(tuple(value(i, v) for i, (v, _) in enumerate(zip(row, types, strict=True))))
            continue
        values = row.split("\t") if len(types) > 1 else [row]
        if len(values) != len(types):
            return "unsupported-type"
        expected.append(tuple(None if v == "NULL" and i not in strings else cell(v, t, True)
                              for i, (v, t) in enumerate(zip(values, types))))
    keys = order_keys(case["query"], fields)
    same = Counter(expected) == Counter(observed)
    if keys:
        def sequence(rows):
            return [tuple(row[k] for k in keys) for row in rows]
        same = same and sequence(expected) == sequence(observed)
    elif keys is not None:
        same = expected == observed
    if typed or not binary:
        return "equal" if same else "mismatch"
    return binary_text_verdict(rows[0], types, binary, observed[0], same)


JAVA_SPACE = " \t\n\x0b\f\r"  # java.util.regex \s


def binary_text_verdict(fixture, types, binary, row, same):
    """Hive text of the one row of a scalar SELECT, binary decoded by new String(bytes, UTF_8).

    The text cannot pin bytes when SQLQueryTestHelper.normalizeTestResults stripped
    trailing \\s from the output, or when U+FFFD stands for any invalid sequence (or a
    literal EF BF BD). A provable text difference is a mismatch, never a refusal.
    """
    last = len(types) - 1
    stripped = last in binary and isinstance(row[last], str) and row[last] != row[last].rstrip(JAVA_SPACE)
    if same:
        replaced = any(isinstance(row[i], str) and "\ufffd" in row[i] for i in binary)
        return "unsupported-type" if stripped or replaced else "equal"
    if not stripped:
        return "mismatch"
    if any(has_scalar(parse_type(t), s) for t in types for s in ("float", "double")):
        # ponytail: no exact float spelling to render, so refuse instead of guessing.
        # No manifest case reaches this; compare stripped cells if one ever does.
        return "unsupported-type"
    text = "\t".join("NULL" if v is None else v for v in row)
    return "unsupported-type" if fixture == text.rstrip(JAVA_SPACE) else "mismatch"


def ansi_off(cases):
    oracles = {}
    for case in cases:
        if (case["file"].startswith("nonansi/") and case["conf"][ANSI] == "false"
                and "rows" in case["expected"]):
            query = case["query"]
            prior = oracles.setdefault(query, case)
            if (prior["schema"], prior["expected"]) != (case["schema"], case["expected"]):
                raise ValueError(f"Conflicting non-ANSI goldens for {query!r}")
    return oracles


def compare_seeded(case, actual):
    fields = actual["fields"]
    if not fields or any(len(f) != 3 or not isinstance(f[0], str) or not isinstance(f[1], str)
                         or type(f[2]) is not bool for f in fields):
        raise ValueError("invalid field metadata")
    expected_field, count, valid = SEEDED_GOLDENS[case["case"]]
    schema = "struct<" + ",".join(f"{name}:{typ}" for name, typ, _ in fields) + ">"
    if fields != [list(expected_field)] or schema != actual["schema"] or case["schema"] != schema:
        return "mismatch", None
    rows = actual["rows"]
    if (not isinstance(rows, list) or len(rows) != count or len(case["expected"]["rows"]) != count
            or any(not isinstance(r, list) or len(r) != 1 for r in rows)):
        return "mismatch", None
    ok = all(valid(r[0]) for r in rows)
    return ("D8", "D8-seeded-random") if ok else ("mismatch", None)


def error_params_match(expected, actual):
    exp_params = expected.get("parameters")
    if exp_params is None:
        return True
    act_params = actual.get("parameters")
    if not isinstance(act_params, dict) or set(act_params.keys()) != set(exp_params.keys()):
        return False
    for key, exp_val in exp_params.items():
        act_val = act_params[key]
        if not isinstance(act_val, str):
            return False
        if key in STRICT_ERROR_PARAMS and act_val != exp_val:
            return False
    return True


def classify(case, actual, oracles, witness=None):
    """Only trusted ANSI-on observations can establish an unneeded failure."""
    if any(key in actual and actual[key] != case.get(key) for key in ("query", "conf")):
        raise ValueError("observation query or configuration differs from manifest")
    if actual.get("grpc_code") == "UNIMPLEMENTED" or actual.get("rejection_id"):
        reason = actual.get("rejection_id")
        if (actual.get("grpc_code") != "UNIMPLEMENTED" or not reason or not REJECTION.fullmatch(reason)
                or actual.get("domain") != "goose-connect" or actual.get("reason") != "UNIMPLEMENTED"
                or actual.get("condition") or actual.get("sql_state") or "rows" in actual):
            raise ValueError("unnumbered or inconsistent UNIMPLEMENTED")
        return "plan", reason
    expected = case["expected"]
    failure = "exception" in actual
    if failure == ("rows" in actual) or failure and not {"condition", "sql_state", "grpc_code"} <= actual.keys():
        raise ValueError("invalid observation")
    if actual.get("condition") == "INTERNAL_ERROR":
        return "invalid", None
    if "exception" not in expected:
        if failure:
            return "mismatch", None
        if case.get("case") in SEEDED_GOLDENS:
            return compare_seeded(case, actual)
        if case.get("case") in EXACT_GOLDENS:
            field, value = EXACT_GOLDENS[case["case"]]
            rows = actual["rows"]
            same = (actual.get("fields") == [field] and isinstance(rows, list) and len(rows) == 1
                    and isinstance(rows[0], list) and len(rows[0]) == 1
                    and type(rows[0][0]) is float and rows[0][0].hex() == value.hex())
            return ("equal" if same and compare_rows(case, actual) == "equal" else "mismatch"), None
        return compare_rows(case, actual), None
    if failure:
        same = (actual["grpc_code"] == "INTERNAL" and actual.get("domain") == "org.apache.spark"
                and actual.get("reason") == expected["exception"]
                and actual["condition"] == expected["errorClass"]
                and actual["sql_state"] == expected["sqlState"]
                and error_params_match(expected, actual))
        return ("equivalent-error" if same else "error-class"), None
    if (expected["exception"].endswith(("AnalysisException", "ParseException"))
            or (expected["errorClass"] or "").startswith(("DATATYPE_MISMATCH", "UNRESOLVED_", "PARSE_"))
            or case["conf"][ANSI] != "true"):
        return "mismatch", None
    if (witness and witness.get("conf", {}).get(ANSI) == "true"
            and witness.get("query") == case["query"] and "rows" in witness):
        # Rows without a timestamp cell carry no zone, so check the recorded conf too.
        if session_zone(witness["conf"]) != session_zone(case["conf"]):
            raise ValueError("witness session zone differs from case")
        ref ={"expected": {"rows": witness["rows"]}, "fields": witness["fields"],
               "schema": witness["schema"], "query": case["query"]}
        same = compare_rows(ref, actual, typed=True, zone=session_zone(case["conf"])) == "equal"
        return ("B-verified" if same else "mismatch"), None
    other = oracles.get(case["query"])
    if (other and session_zone(other.get("conf", {})) == session_zone(case["conf"])
            and compare_rows(other, actual) == "mismatch"):
        return "mismatch", None
    return "B-unverifiable", None
