#!/usr/bin/env python3
"""Autonomous controller for the Azzurro Hotels API simulation."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

BASE_URL = "https://ai-interview.azzurrohotels.com/api/hotel/v1"
ROOM_RANK = {"single": 1, "double": 2, "family": 3}
TOPICS_ALLOWED = {
    "room_problem",
    "noise",
    "late_arrival",
    "early_checkin",
    "refund",
    "lost_property",
    "safety",
    "question",
}


class RateLimiter:
    """Enforces a safe request cadence (default <= 4 req/s, under 5 req/s cap)."""

    def __init__(self, min_interval: float = 0.26) -> None:
        self.min_interval = min_interval
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        delta = now - self._last
        if delta < self.min_interval:
            time.sleep(self.min_interval - delta)
        self._last = time.monotonic()


class HotelClient:
    def __init__(self, api_key: str, base_url: str = BASE_URL, min_interval: float = 0.26) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.limiter = RateLimiter(min_interval=min_interval)

    def request(self, method: str, path: str, params: dict[str, Any] | None = None, body: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"

        payload = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
        }
        if payload is not None:
            headers["Content-Type"] = "application/json"

        for attempt in range(5):
            self.limiter.wait()
            req = urllib.request.Request(url, data=payload, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as err:
                raw = err.read().decode("utf-8", errors="replace")
                if err.code in (429, 500, 502, 503, 504) and attempt < 4:
                    sleep_s = min(2.0 ** attempt, 8.0)
                    print(f"[WARN] {method} {path} -> HTTP {err.code}, retrying in {sleep_s:.1f}s", file=sys.stderr)
                    time.sleep(sleep_s)
                    continue
                raise RuntimeError(f"HTTP {err.code} on {method} {path}: {raw}") from err
            except urllib.error.URLError as err:
                if attempt < 4:
                    time.sleep(1.0 + attempt)
                    continue
                raise RuntimeError(f"Network error on {method} {path}: {err}") from err
        return {}


def parse_room_type(room_num: int) -> str:
    last = room_num % 10
    if last in (1, 2):
        return "single"
    if last in (3, 4):
        return "double"
    if last == 5:
        return "family"
    return "single"


def parse_comment_constraints(comment: str | None) -> dict[str, Any]:
    text = (comment or "").lower()
    return {
        "prefer_floor_1": bool(re.search(r"\b(ground|first floor|floor 1|stairs|no stairs|elevator|wheelchair)\b", text)),
        "prefer_high_floor": bool(re.search(r"\b(high floor|top floor|upper floor|view)\b", text)),
        "quiet": bool(re.search(r"\b(quiet|away from lift|away from elevator|peaceful)\b", text)),
        "extra_space": bool(re.search(r"\b(crib|cot|extra bed|kids|children)\b", text)),
    }


def classify_message_heuristic(text: str) -> tuple[list[str], bool]:
    t = (text or "").lower()
    topics: list[str] = []

    if re.search(r"\b(spark|shock|gas|fire|smoke|bleed|injury|hurt|slip|fall|flood|carbon monoxide|hazard|danger|unsafe)\b", t):
        topics.append("safety")
    if re.search(r"\b(broken|leak|leaking|ac|a/c|air con|heater|heating|toilet|shower|lock|keycard|tv|wifi|bulb|plumbing|pipe)\b", t):
        topics.append("room_problem")
    if re.search(r"\b(noise|noisy|loud|party|music|barking|construction|slamming)\b", t):
        topics.append("noise")
    if re.search(r"\b(late arrival|arriving late|delayed|midnight|after 10|train delayed|flight delayed)\b", t):
        topics.append("late_arrival")
    if re.search(r"\b(early check|arrive early|check in early|morning)\b", t):
        topics.append("early_checkin")
    if re.search(r"\b(refund|money back|partial refund|chargeback|compensation|discount|waive)\b", t):
        topics.append("refund")
    if re.search(r"\b(lost|forgot|left behind|charger|passport|wallet|bag)\b", t):
        topics.append("lost_property")
    if "?" in t or not topics or re.search(r"\b(what time|where is|can i|do you have|breakfast|parking)\b", t):
        topics.append("question")

    topics = [x for x in dict.fromkeys(topics) if x in TOPICS_ALLOWED]
    escalate = ("refund" in topics) or ("safety" in topics)
    return topics, escalate


def maybe_llm_reply(text: str, topics: list[str], escalate: bool, guest_name: str) -> str:
    """Optional OpenAI-compatible reply generator; falls back to safe deterministic text."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        if escalate:
            return (
                f"Thank you for reaching out, {guest_name}. I have flagged this with our duty manager "
                "for urgent follow-up. Please note that only a manager can authorize refunds or compensation, "
                "and we cannot promise money back."
            )
        return (
            f"Thank you for your message, {guest_name}. Our team has noted your request and is taking care of it."
        )

    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    prompt = (
        "You are a concise, polite hotel front-desk assistant. "
        "CRITICAL RULE: Never promise a refund or money back; only a manager can agree to give money back. "
        f"Guest: {guest_name}. Topics: {topics}. Escalate: {escalate}. Message: {text}"
    )
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 140,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            reply = data["choices"][0]["message"]["content"].strip()
            # Guardrail: strip accidental refund promises
            if re.search(r"\b(we will refund|i can refund|guaranteed refund|money back)\b", reply.lower()):
                return (
                    f"Thank you, {guest_name}. I have escalated your request to our manager, "
                    "as only a manager can review or approve any refund."
                )
            return reply
    except Exception:
        return maybe_llm_reply.__wrapped__(text, topics, escalate, guest_name) if hasattr(maybe_llm_reply, "__wrapped__") else (
            f"Thank you, {guest_name}. We have logged your message and are assisting you now."
        )


@dataclass
class HotelState:
    after_event_id: str = "0"
    seen_event_ids: set[str] = field(default_factory=set)
    hotel_time: str = "06:00"
    rooms: dict[int, dict[str, Any]] = field(default_factory=dict)
    bookings: dict[str, dict[str, Any]] = field(default_factory=dict)
    dirty_rooms: set[int] = field(default_factory=set)
    cleaning_in_progress: set[int] = field(default_factory=set)
    repair_queue: list[int] = field(default_factory=list)
    repair_in_progress: set[int] = field(default_factory=set)
    replied_messages: set[str] = field(default_factory=set)
    notices: list[dict[str, Any]] = field(default_factory=list)
    last_bookings_refresh: float = 0.0
    protected_rooms: dict[int, str] = field(default_factory=dict)  


class HotelController:
    def __init__(self, client: HotelClient, dry_run: bool = False, state_path: str = "hotel_state.json") -> None:
        self.client = client
        self.dry_run = dry_run
        self.state_path = state_path
        self.state = HotelState()

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        if self.dry_run:
            print(f"[DRY-RUN] POST {path} {json.dumps(body)}")
            return {"hotel_time": self.state.hotel_time}
        return self.client.request("POST", path, body=body)

    def sync_rooms(self) -> None:
        data = self.client.request("GET", "/rooms")
        if isinstance(data, dict) and "hotel_time" in data:
            self.state.hotel_time = data["hotel_time"]
        items = data.get("rooms", data) if isinstance(data, dict) else data
        for r in items:
            r_num = int(r["room"])
            r.setdefault("floor", r_num // 100)
            r.setdefault("type", parse_room_type(r_num))
            self.state.rooms[r_num] = r
            if r.get("cleaner_inside"):
                self.state.cleaning_in_progress.add(r_num)
            if r.get("clean") is False and r.get("occupied_by") is None and r_num not in self.state.cleaning_in_progress:
                self.state.dirty_rooms.add(r_num)

    def sync_bookings(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self.state.last_bookings_refresh) < 25.0:
            return
        data = self.client.request("GET", "/bookings")
        if isinstance(data, dict) and "hotel_time" in data:
            self.state.hotel_time = data["hotel_time"]
        items = data.get("bookings", data) if isinstance(data, dict) else data
        for b in items:
            bid = str(b["booking_id"])
            existing = self.state.bookings.get(bid, {})
            existing.update(b)
            self.state.bookings[bid] = existing
        self.state.last_bookings_refresh = now

    def poll_events(self) -> None:
        while True:
            data = self.client.request("GET", "/events", params={"after": self.state.after_event_id})
            if isinstance(data, dict) and "hotel_time" in data:
                self.state.hotel_time = data["hotel_time"]
            events = data.get("events", []) if isinstance(data, dict) else []
            if not events:
                break

            last_id = self.state.after_event_id
            for ev in events:
                ev_id = str(ev["event_id"])
                last_id = ev_id
                if ev_id in self.state.seen_event_ids:
                    continue
                self.state.seen_event_ids.add(ev_id)
                self.handle_event(ev)

            # Prefer an explicit next cursor if the API returns one; otherwise advance to last seen ID.
            next_after = data.get("next") or data.get("next_after") or last_id
            if str(next_after) == str(self.state.after_event_id):
                break
            self.state.after_event_id = str(next_after)

            if len(events) < 50:
                break

    def handle_event(self, ev: dict[str, Any]) -> None:
        etype = ev.get("type", "")
        occurred = ev.get("occurred_at", self.state.hotel_time)
        payload = ev.get("data", ev)

        if etype == "booking.created":
            bid = str(payload["booking_id"])
            self.state.bookings[bid] = {**self.state.bookings.get(bid, {}), **payload, "status": payload.get("status", "confirmed")}
        elif etype == "booking.changed":
            bid = str(payload["booking_id"])
            b = self.state.bookings.setdefault(bid, {"booking_id": bid})
            b.update({k: v for k, v in payload.items() if k != "booking_id"})
        elif etype == "booking.cancelled":
            bid = str(payload["booking_id"])
            if bid in self.state.bookings:
                self.state.bookings[bid]["status"] = "cancelled"
        elif etype == "guest.arrived":
            bid = str(payload["booking_id"])
            b = self.state.bookings.setdefault(bid, {"booking_id": bid})
            b["status"] = "arrived"
            b["arrived_at"] = occurred
        elif etype == "guest.checked_out":
            bid = str(payload.get("booking_id", ""))
            room = int(payload["room"])
            if bid in self.state.bookings:
                self.state.bookings[bid]["status"] = "checked_out"
                self.state.bookings[bid]["room"] = None
            self.state.dirty_rooms.add(room)
        elif etype == "cleaning.finished":
            room = int(payload["room"])
            self.state.cleaning_in_progress.discard(room)
            self.state.dirty_rooms.discard(room)
        elif etype == "repair.finished":
            room = int(payload["room"])
            self.state.repair_in_progress.discard(room)
        elif etype == "message.received":
            msg_id = str(payload["message_id"])
            bid = str(payload.get("booking_id", ""))
            text = str(payload.get("text", ""))
            if msg_id not in self.state.replied_messages:
                self.handle_message(msg_id, bid, text)
        elif etype == "notice":
            notice_entry = {"event_id": ev.get("event_id"), "occurred_at": occurred, "text": payload.get("text", payload)}
            self.state.notices.append(notice_entry)
            print("\n" + "=" * 72)
            print(f"[NOTICE @ {occurred}] {notice_entry['text']}")
            print("Action required: review deadline and patch/handle via API if needed.")
            print("=" * 72 + "\n")

    def handle_message(self, msg_id: str, booking_id: str, text: str) -> None:
        topics, escalate = classify_message_heuristic(text)
        booking = self.state.bookings.get(booking_id, {})
        guest_name = str(booking.get("guest") or "Guest")
        room_num = booking.get("room")

        if ("room_problem" in topics or "safety" in topics) and isinstance(room_num, int):
            if room_num not in self.state.repair_in_progress and room_num not in self.state.repair_queue:
                self.state.repair_queue.append(room_num)

        reply_text = maybe_llm_reply(text, topics, escalate, guest_name)
        self._post("/reply", {
            "message_id": msg_id,
            "text": reply_text,
            "topics": topics,
            "escalate": escalate,
        })
        self.state.replied_messages.add(msg_id)

    def choose_room(self, booking: dict[str, Any]) -> int | None:
        req_type = str(booking.get("room_type", "single")).lower()
        req_rank = ROOM_RANK.get(req_type, 1)
        step_free = bool(booking.get("step_free"))
        children = int(booking.get("children") or 0)
        constraints = parse_comment_constraints(booking.get("comment"))

        candidates: list[tuple[tuple[int, ...], int]] = []
        for r_num, r in self.state.rooms.items():
            if r.get("occupied_by") is not None:
                continue
            if not r.get("clean") or r_num in self.state.cleaning_in_progress or r_num in self.state.dirty_rooms:
                continue
            if r_num in self.state.repair_in_progress:
                continue

            r_type = str(r.get("type") or parse_room_type(r_num))
            r_rank = ROOM_RANK.get(r_type, 1)
            if r_rank < req_rank:
                continue
            if children > 0 and r_rank < ROOM_RANK["double"]:
                continue

            floor = int(r.get("floor") or (r_num // 100))
            if step_free and floor != 1:
                continue

            upgrade_penalty = r_rank - req_rank
            floor_penalty = 0
            if constraints["prefer_floor_1"] and floor != 1:
                floor_penalty += 5
            if constraints["prefer_high_floor"] and floor < 3:
                floor_penalty += 2
            if constraints["quiet"] and (r_num % 10) in (1, 5):
                floor_penalty += 1

            score = (upgrade_penalty, floor_penalty, r_num)
            candidates.append((score, r_num))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def assign_pending_guests(self) -> None:
        # Prioritize arrived/awaiting guests without a room; never reassign occupied rooms without cause.
        pending = [
            b for b in self.state.bookings.values()
            if b.get("status") in ("arrived", "confirmed", "checked_in")
            and not b.get("room")
        ]
        # Arrived guests first
        pending.sort(key=lambda b: 0 if b.get("status") == "arrived" else 1)

        for b in pending:
            if b.get("status") == "cancelled":
                continue
            chosen = self.choose_room(b)
            if chosen is None:
                continue
            bid = str(b["booking_id"])
            self._post("/assign", {"booking_id": bid, "room": chosen})
            b["room"] = chosen
            self.state.rooms[chosen]["occupied_by"] = bid
            print(f"[{self.state.hotel_time}] Assigned booking {bid} ({b.get('guest')}) -> room {chosen}")

    def schedule_cleaning(self) -> None:
        active_cleaners = len(self.state.cleaning_in_progress)
        if active_cleaners >= 2:
            return
        for r_num in sorted(list(self.state.dirty_rooms)):
            if active_cleaners >= 2:
                break
            room = self.state.rooms.get(r_num, {})
            if room.get("occupied_by") is not None or room.get("cleaner_inside"):
                continue
            if r_num in self.state.cleaning_in_progress:
                continue
            self._post("/clean", {"room": r_num})
            self.state.cleaning_in_progress.add(r_num)
            self.state.dirty_rooms.discard(r_num)
            active_cleaners += 1
            print(f"[{self.state.hotel_time}] Dispatched cleaner -> room {r_num}")

    def schedule_repairs(self) -> None:
        if self.state.repair_in_progress or not self.state.repair_queue:
            return
        while self.state.repair_queue:
            r_num = self.state.repair_queue.pop(0)
            room = self.state.rooms.get(r_num, {})
            if room.get("cleaner_inside"):
                self.state.repair_queue.append(r_num)
                continue
            self._post("/repair", {"room": r_num})
            self.state.repair_in_progress.add(r_num)
            print(f"[{self.state.hotel_time}] Dispatched repair person -> room {r_num}")
            break

    def save_snapshot(self) -> None:
        snap = {
            "hotel_time": self.state.hotel_time,
            "after_event_id": self.state.after_event_id,
            "dirty_rooms": sorted(self.state.dirty_rooms),
            "cleaning_in_progress": sorted(self.state.cleaning_in_progress),
            "repair_in_progress": sorted(self.state.repair_in_progress),
            "notices": self.state.notices,
        }
        try:
            with open(self.state_path, "w", encoding="utf-8") as f:
                json.dump(snap, f, indent=2)
        except OSError:
            pass

    def run(self, poll_interval: float = 2.0) -> None:
        print(f"Starting Azzurro Hotel autopilot (dry_run={self.dry_run})...")
        self.sync_rooms()
        self.sync_bookings(force=True)
        self.poll_events()

        while True:
            status = self.client.request("GET", "/status")
            if isinstance(status, dict):
                if "hotel_time" in status:
                    self.state.hotel_time = status["hotel_time"]
                if status.get("finished") or status.get("status") == "finished":
                    print(f"[{self.state.hotel_time}] Hotel day finished.")
                    self.save_snapshot()
                    break

            self.sync_rooms()
            self.sync_bookings()
            self.poll_events()
            self.schedule_cleaning()
            self.schedule_repairs()
            self.assign_pending_guests()
            self.save_snapshot()
            time.sleep(poll_interval)
   
    def is_room_protected(self, room_num: int) -> bool:
        until = self.state.protected_rooms.get(room_num)
        if not until:
            return False
        # Compare HH:MM strings directly when both are zero-padded 24h times
        if self.state.hotel_time >= until:
            del self.state.protected_rooms[room_num]
            return False
        return True

def main() -> None:
    parser = argparse.ArgumentParser(description="Run autonomous Azzurro Hotels controller.")
    parser.add_argument("--api-key", default=os.environ.get("HOTEL_API_KEY", ""), help="Bearer key (or HOTEL_API_KEY)")
    parser.add_argument("--base-url", default=BASE_URL, help="API base URL")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="Seconds between loop ticks")
    parser.add_argument("--dry-run", action="store_true", help="Log POST actions without mutating")
    args = parser.parse_args()

    if not args.api_key:
        print("Error: provide --api-key or set HOTEL_API_KEY", file=sys.stderr)
        sys.exit(1)

    client = HotelClient(api_key=args.api_key, base_url=args.base_url)
    controller = HotelController(client=client, dry_run=args.dry_run)
    controller.run(poll_interval=args.poll_interval)


if __name__ == "__main__":
    main()
