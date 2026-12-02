"""Deterministic everyday actions (alarms, timers, reminders) decided with Jev.

Jev makes the judgments; code makes the decision and does the arithmetic:
  1. One Jev request routes the utterance (set_alarm / set_timer / set_reminder / cancel /
     other), plus a Noul for "is this a device action at all" as the null-case guard, plus
     speculative fan-out questions that only matter for some intents (am/pm, recurrence,
     which kind to cancel). Questions share state and run in parallel, so it is one call.
  2. Code parses times and durations from the words (digits and spoken numbers).
  3. A small truth table maps those answers to one concrete action, or to "not an action".

Nothing here is generative: the spoken confirmation is a template filled from parsed values.
"""
import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from aiohttp import ClientSession, ClientTimeout

TYPESAFE_URL = "https://api.typesafe.ai/v1/systemone"
MODEL = os.environ.get("JEV_MODEL", "jev-latest")
TZ = ZoneInfo(os.environ.get("VOICE_WORKER_TZ", "America/Toronto"))
_KEY_FILE = os.path.join(os.path.dirname(__file__), ".typesafe_key")


def _key() -> str:
    if os.environ.get("TYPESAFE_API_KEY"):
        return os.environ["TYPESAFE_API_KEY"]
    with open(_KEY_FILE) as f:
        return f.read().strip()


# ---- All question wording lives here, in one place, for audit and edits. ----
QUESTIONS = {
    "intent": {
        "type": "choice",
        "instructions": "What does the user want the assistant to do?",
        "criteria": {
            "set_alarm": "Set an alarm to ring at a clock time",
            "set_timer": "Start a countdown timer for a length of time",
            "set_reminder": "Remind the user about something at a time or after a delay",
            "cancel": "Cancel or stop an alarm, timer, or reminder",
            "other": "Anything else: questions, chat, lookups, or other commands",
        },
    },
    # Null-case guard: a Choice always picks something, so ask separately whether it is an action.
    "is_device_action": {
        "type": "noul",
        "instructions": "Is the user asking to set, start, or cancel an alarm, timer, or reminder?",
    },
    # Speculative: only read when a clock time without am/pm was parsed.
    "time_is_pm": {
        "type": "noul",
        "instructions": "Does the user mean a time in the afternoon or evening (PM) rather than the morning?",
        "criteria": {"true": "The time is after noon, e.g. dinner, tonight, this evening, 5 for an afternoon task",
                     "false": "The time is in the morning, e.g. waking up, breakfast, early start"},
    },
    "recurs_weekdays": {
        "type": "noul",
        "instructions": "Does the user want this to repeat every weekday?",
    },
    # Router for the agent handoff, asked in the same request (speculative fan-out).
    "needs_lookup": {
        "type": "noul",
        "instructions": "To answer the user well, would an assistant need to check the clock or search for "
                        "current or recent information it cannot know from memory?",
        "criteria": {"true": "Answering needs the clock, current information, recent events, or a web search",
                     "false": "Small talk, opinions, jokes, or stable general knowledge anyone could answer from memory"},
    },
    "cancel_kind": {
        "type": "choice",
        "instructions": "Which kind of item does the user want to cancel?",
        "criteria": {"alarm": "An alarm", "timer": "A timer", "reminder": "A reminder", "all": "Everything that is set"},
    },
}

# Backchannel reaction, asked on the user's words so far while they are still talking.
REACTION_QUESTION = {
    "reaction": {
        "type": "choice",
        "instructions": "A friend is listening to the speaker and makes a short sound to show they're listening. "
                        "Which reaction fits what the speaker has said so far?",
        "criteria": {
            "acknowledge": "Neutral listening: the speaker is explaining or telling something ordinary",
            "agree": "The speaker states an opinion or point a friend would agree with",
            "surprise": "The speaker says something unexpected, impressive, or hard to believe",
            "empathy": "The speaker describes something bad, frustrating, sad, or painful that happened to them",
            "thinking": "The speaker poses a problem, idea, or plan to think about",
            "amused": "The speaker says something funny or lighthearted",
        },
    }
}


async def reaction(partial: str, session: ClientSession, timeout_s: float = 0.6) -> str:
    """Pick a backchannel category for the user's words so far. Falls back to 'acknowledge' when the
    words are too few, the call is slow, or it fails: a cue must never be missed or delayed."""
    if len(partial.split()) < 3:
        return "acknowledge"
    body = {"model": MODEL, "state": {"speaker_so_far": partial[-600:]}, "questions": REACTION_QUESTION}
    try:
        async with session.post(TYPESAFE_URL, json=body, timeout=ClientTimeout(total=timeout_s),
                                headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"}) as r:
            if r.status != 200:
                return "acknowledge"
            a = (await r.json(content_type=None))["answers"]["reaction"]
        # A weak pick is worse than a neutral one: emotional reactions need a clear signal.
        return a["choice"] if a["probabilities"][a["choice"]] >= 0.5 else "acknowledge"
    except Exception:
        return "acknowledge"


# ---- Code: parse numbers, times, durations from the words. ----
_UNITS = {"zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
          "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
          "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
          "nineteen": 19, "a": 1, "an": 1}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_WORDS = {**_UNITS, **_TENS, "half": 30, "quarter": 15}


def _words_to_digits(text: str) -> str:
    """'seven thirty' -> '7 30', 'twenty five minutes' -> '25 minutes'."""
    toks = re.findall(r"[a-z]+|\d+(?:[.:]\d+)?|[^a-z\d\s]", text.lower())
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t in _TENS:
            v = _TENS[t]
            if i + 1 < len(toks) and toks[i + 1] in _UNITS and 0 < _UNITS[toks[i + 1]] < 10:
                v += _UNITS[toks[i + 1]]; i += 1
            out.append(str(v))
        elif t in _UNITS and t not in ("a", "an", "oh"):
            out.append(str(_UNITS[t]))
        elif t == "oh" and out and out[-1].isdigit():
            out.append("0")   # "seven oh five"
        else:
            out.append(t)
        i += 1
    s = " ".join(out)
    s = re.sub(r"\b(\d+) 0 (\d)\b", r"\1 0\2", s)           # 7 0 5 -> 7 05
    return s


_DUR = re.compile(r"\b(\d+(?:\.\d+)?|an?|half an?|a half)\s*(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b")


def parse_duration(text: str) -> int | None:
    """Total seconds from phrases like '10 minutes', 'an hour and a half', '1 hour 20 minutes'."""
    s = _words_to_digits(text)
    total, hit = 0, False
    for m in _DUR.finditer(s):
        n_raw, unit = m.group(1), m.group(2)
        n = 0.5 if n_raw.startswith("half") or n_raw == "a half" else (1 if n_raw in ("a", "an") else float(n_raw))
        mult = 3600 if unit.startswith("h") else 60 if unit.startswith("m") else 1
        total += int(n * mult); hit = True
    if re.search(r"\band a half\b", s) and hit:
        total += 1800 if re.search(r"hours?\s+and a half", s) else 30 if re.search(r"minutes?\s+and a half", s) else 0
    return total if hit else None


_CLOCK = re.compile(r"\b(\d{1,2})(?:[:. ](\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?\b")


def parse_clock(text: str):
    """Return (hour, minute, ampm or None) for the first plausible clock time, else None."""
    s = _words_to_digits(text)
    s = s.replace("noon", "12 pm").replace("midnight", "12 am")
    # Ignore numbers that belong to a duration ("in 20 minutes").
    s_wo_dur = _DUR.sub(" ", s)
    for m in _CLOCK.finditer(s_wo_dur):
        h = int(m.group(1)); mi = int(m.group(2) or 0); ap = m.group(3)
        if 0 <= h <= 23 and 0 <= mi <= 59:
            ap = None if not ap else ("pm" if ap.startswith("p") else "am")
            return h, mi, ap
    return None


@dataclass
class Action:
    kind: str                      # alarm | timer | reminder | cancel | none
    label: str = ""
    fire_at: float | None = None   # epoch seconds
    seconds: int | None = None
    recurs: str | None = None      # "weekdays" or None
    cancel_kind: str | None = None
    needs_lookup: float = 0.0      # Jev probability the request needs the background agent
    say: str = ""                  # confirmation, filled from parsed values
    debug: dict = field(default_factory=dict)


def _next_clock(h: int, mi: int, now: datetime) -> datetime:
    t = now.replace(hour=h, minute=mi, second=0, microsecond=0)
    return t if t > now else t + timedelta(days=1)


def _fmt_time(dt: datetime) -> str:
    return dt.strftime("%-I:%M %p").replace(":00 ", " ")


def _fmt_dur(sec: int) -> str:
    h, rem = divmod(sec, 3600); m, s = divmod(rem, 60)
    parts = [f"{h} hour{'s' * (h != 1)}" if h else "", f"{m} minute{'s' * (m != 1)}" if m else "",
             f"{s} second{'s' * (s != 1)}" if s and not h else ""]
    return " ".join(p for p in parts if p) or "0 seconds"


def _reminder_label(text: str) -> str:
    m = re.search(r"\bremind me\b(?:.*?\b(?:to|about|that)\b)?\s*(.+)", text, re.I)
    label = m.group(1) if m else text
    # "remind me at 5.15 to leave": the task follows the last " to ".
    m2 = re.search(r"\bto\s+(.+)$", label, re.I)
    if re.match(r"^(at|in|after)\b", label, re.I) and m2:
        label = m2.group(1)
    label = re.sub(r"\b(in|at|after)\s+.*$", "", label, flags=re.I).strip(" .,!?")
    label = re.sub(r"^(in|at|after)\s+\S+(\s+\S+)?\s+(minutes?|hours?|seconds?)?\s*(to\s+)?", "", label, flags=re.I)
    # Speak back in second person: "take my pills" -> "take your pills".
    swaps = {"my": "your", "me": "you", "i": "you", "mine": "yours", "myself": "yourself", "i'm": "you're"}
    label = " ".join(swaps.get(w.lower(), w) for w in label.split())
    return label or "your reminder"


async def decide(utterance: str, session: ClientSession | None = None) -> Action:
    """Route one utterance. Returns Action(kind='none') when it is not a device action."""
    started = time.monotonic()
    own = session is None
    s = session or ClientSession(timeout=ClientTimeout(total=8))
    try:
        body = {"model": MODEL, "state": {"utterance": utterance}, "questions": QUESTIONS}
        async with s.post(TYPESAFE_URL, json=body,
                          headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"}) as r:
            data = await r.json(content_type=None)
            if r.status != 200 or "answers" not in data:
                # A failed call is an error, never a silent "not an action".
                raise RuntimeError(f"TypeSafe HTTP {r.status}: {str(data)[:200]}")
    finally:
        if own:
            await s.close()
    a = data["answers"]
    intent = a["intent"]["choice"]
    p_action = a["is_device_action"]["noul"]
    p_lookup = a["needs_lookup"]["noul"]
    dbg = {"intent": intent, "p_intent": round(max(a["intent"]["probabilities"].values()), 3),
           "p_action": round(p_action, 3), "p_lookup": round(p_lookup, 3),
           "ms": int((time.monotonic() - started) * 1000)}
    now = datetime.now(TZ)

    # Truth table. The Noul guards the Choice; the band between thresholds is "not sure" -> none.
    if intent == "other" or p_action < 0.7:
        return Action("none", needs_lookup=p_lookup, debug=dbg)

    if intent == "cancel":
        kind = a["cancel_kind"]["choice"]
        return Action("cancel", cancel_kind=kind, debug=dbg,
                      say=f"Okay, cancelling {'everything' if kind == 'all' else 'your ' + kind}.")

    dur = parse_duration(utterance)
    clock = parse_clock(utterance)
    dbg.update({"duration_s": dur, "clock": clock})

    if intent == "set_timer":
        if not dur:
            return Action("none", debug={**dbg, "why": "timer without a duration"})
        return Action("timer", seconds=dur, fire_at=time.time() + dur, label="timer", debug=dbg,
                      say=f"Timer set for {_fmt_dur(dur)}.")

    if intent == "set_reminder" and dur and not clock:
        label = _reminder_label(utterance)
        return Action("reminder", label=label, seconds=dur, fire_at=time.time() + dur, debug=dbg,
                      say=f"Okay, in {_fmt_dur(dur)} I'll remind you to {label}.")

    if intent in ("set_alarm", "set_reminder"):
        if not clock:
            return Action("none", debug={**dbg, "why": "no time found"})
        h, mi, ap = clock
        if ap == "pm" and h < 12:
            h += 12
        elif ap == "am" and h == 12:
            h = 0
        elif ap is None and h <= 12:
            # am/pm is a judgment; arithmetic stays in code.
            pm = a["time_is_pm"]["noul"]
            dbg["p_pm"] = round(pm, 3)
            if pm >= 0.5 and h < 12:
                h += 12
            # Near 0.5 the words do not settle am/pm; say it out loud so the user can correct it.
            dbg["ampm_unsure"] = 0.3 < pm < 0.7
        when = _next_clock(h, mi, now)
        recurs = "weekdays" if a["recurs_weekdays"]["noul"] >= 0.7 else None
        if intent == "set_alarm":
            day = "every weekday" if recurs else ("tomorrow" if when.date() > now.date() else "today")
            say = f"Alarm set for {_fmt_time(when)} {day}."
            if dbg.get("ampm_unsure"):
                say += " Say so if you meant the other half of the day."
            return Action("alarm", fire_at=when.timestamp(), recurs=recurs, label="alarm", debug=dbg, say=say)
        label = _reminder_label(utterance)
        say = f"Okay, I'll remind you to {label} at {_fmt_time(when)}."
        if dbg.get("ampm_unsure"):
            say += " Say so if you meant the other half of the day."
        return Action("reminder", label=label, fire_at=when.timestamp(), debug=dbg, say=say)

    return Action("none", debug=dbg)


def to_event(action: Action) -> dict:
    d = asdict(action)
    d["type"] = "action.set" if action.kind not in ("none", "cancel") else f"action.{action.kind}"
    return d


if __name__ == "__main__":
    import asyncio, sys
    async def main():
        for u in (sys.argv[1:] or ["wake me up at seven thirty tomorrow"]):
            act = await decide(u)
            print(f"{u!r}\n  -> {act.kind} {act.say!r} {act.debug}")
    asyncio.run(main())
