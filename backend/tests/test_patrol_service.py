"""Service-flow tests for patrol dispatching with an in-memory model layer.

The fake store serializes transactions the way the session row lock does in
PostgreSQL, so the orchestration logic (candidate exclusion, idempotent
retries, late reports, read-back snapshots) is exercised end to end.
"""
import threading
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from src.domain.patrol import posterior_empty
from src.enums import PatrolStrategy, Verdict
from src.errors import Problem
from src.schemas.patrols import PatrolSessionInput, ReportInput
from src.services import patrols as service


PROBS = [0.9, 0.1, 0.6, 0.4, 0.55]
RUN_ID = uuid4()


class FakePool:
    def __init__(self, store):
        self.store = store

    def connection(self):
        store = self.store

        class Transaction:
            def __enter__(self):
                store.lock.acquire()
                return store

            def __exit__(self, *exc):
                store.lock.release()
                return False

        return Transaction()


class FakeStore:
    def __init__(self, verdict=Verdict.APPROVE):
        self.lock = threading.Lock()
        self.sessions = {}
        self.dispatch_rows = []
        self.report_rows = []
        self.audit_events = []
        self.run = {
            "id": RUN_ID,
            "report": {"artifact": {"records": [
                {"id": f"s{i}", "standby_probability": prob} for i, prob in enumerate(PROBS)
            ]}},
        }
        self.review = {"run_id": RUN_ID, "verdict": verdict}

    # runs / reviews / audit model surface
    def run_retrieve(self, conn, run_id, lock=False):
        return self.run if run_id == RUN_ID else None

    def review_retrieve(self, conn, run_id):
        return self.review if run_id == RUN_ID else None

    def audit_record(self, conn, actor_id, action, resource, details):
        self.audit_events.append({"actor": actor_id, "action": action, "resource": str(resource)})

    # patrol model surface
    def create_session(self, conn, run_id, zone, empty_total, roster, actor):
        if any(row["run_id"] == run_id and row["zone"] == zone for row in self.sessions.values()):
            return None
        row = {"id": uuid4(), "run_id": run_id, "zone": zone, "empty_total": empty_total,
               "roster": roster, "created_by": actor, "created_at": datetime.now(timezone.utc)}
        self.sessions[row["id"]] = row
        return row

    def session(self, conn, session_id, lock=False):
        return self.sessions.get(session_id)

    def sessions_for_run(self, conn, run_id, limit, offset):
        rows = [row for row in self.sessions.values() if row["run_id"] == run_id]
        return rows[offset:offset + limit]

    def dispatch_by_key(self, conn, session_id, actor, key):
        for row in self.dispatch_rows:
            if (row["session_id"], row["created_by"], row["request_key"]) == (session_id, actor, key):
                return row
        return None

    def dispatches(self, conn, session_id):
        return [row for row in self.dispatch_rows if row["session_id"] == session_id]

    def dispatch(self, conn, session_id, dispatch_id):
        for row in self.dispatch_rows:
            if row["session_id"] == session_id and row["id"] == dispatch_id:
                return row
        return None

    def insert_dispatch(self, conn, session_id, stall_id, strategy, probability, reason, key, actor):
        assert all(row["stall_id"] != stall_id for row in self.dispatches(conn, session_id))
        assert self.dispatch_by_key(conn, session_id, actor, key) is None
        row = {"id": uuid4(), "session_id": session_id, "stall_id": stall_id, "strategy": strategy,
               "probability": probability, "reason": reason, "request_key": key,
               "created_by": actor, "created_at": datetime.now(timezone.utc)}
        self.dispatch_rows.append(row)
        return row

    def reports(self, conn, session_id):
        return [row for row in self.report_rows if row["session_id"] == session_id]

    def report_for_stall(self, conn, session_id, stall_id):
        for row in self.report_rows:
            if row["session_id"] == session_id and row["stall_id"] == stall_id:
                return row
        return None

    def insert_report(self, conn, session_id, stall_id, empty, actor):
        assert self.report_for_stall(conn, session_id, stall_id) is None
        row = {"id": uuid4(), "session_id": session_id, "stall_id": stall_id, "empty": empty,
               "created_by": actor, "created_at": datetime.now(timezone.utc)}
        self.report_rows.append(row)
        return row


@pytest.fixture
def store(monkeypatch):
    fake = FakeStore()
    monkeypatch.setattr("src.services.patrols.pool", FakePool(fake))
    for name in ("create_session", "session", "sessions_for_run", "dispatch_by_key", "dispatches",
                 "dispatch", "insert_dispatch", "reports", "report_for_stall", "insert_report"):
        monkeypatch.setattr(f"src.models.patrols.{name}", getattr(fake, name))
    monkeypatch.setattr("src.models.runs.retrieve", fake.run_retrieve)
    monkeypatch.setattr("src.models.reviews.retrieve", fake.review_retrieve)
    monkeypatch.setattr("src.models.audit.record", fake.audit_record)
    return fake


def make_session(store, empty_total=2):
    return service.create_session(RUN_ID, PatrolSessionInput(empty_total=empty_total), uuid4())


def test_create_session_requires_approval(monkeypatch):
    fake = FakeStore(verdict=Verdict.REJECT)
    monkeypatch.setattr("src.services.patrols.pool", FakePool(fake))
    monkeypatch.setattr("src.models.runs.retrieve", fake.run_retrieve)
    monkeypatch.setattr("src.models.reviews.retrieve", fake.review_retrieve)
    with pytest.raises(Problem) as error:
        service.create_session(RUN_ID, PatrolSessionInput(empty_total=2), uuid4())
    assert error.value.status == 409
    with pytest.raises(Problem) as error:
        service.create_session(uuid4(), PatrolSessionInput(empty_total=2), uuid4())
    assert error.value.status == 404


def test_create_session_rejects_inconsistent_total(store):
    with pytest.raises(Problem) as error:
        make_session(store, empty_total=len(PROBS) + 1)
    assert error.value.status == 422
    assert error.value.code == "empty_total_inconsistent"


def test_create_session_conflict_on_same_zone(store):
    make_session(store)
    with pytest.raises(Problem) as error:
        make_session(store)
    assert error.value.status == 409
    assert error.value.code == "patrol_session_exists"


def test_strategies_pick_expected_stalls(store):
    session = make_session(store)
    posterior = posterior_empty(PROBS, 2)
    first = service.claim_dispatch(session["id"], PatrolStrategy.STANDBY, uuid4(), "k1")
    assert first["stall_id"] == f"s{posterior.index(max(posterior))}"
    assert first["probability"] == pytest.approx(max(posterior), abs=1e-6)
    assert first["reason"]["rule"] == "max_empty_probability"
    # The stall on its way stays in the conditioning ensemble (same posterior as
    # the first claim); it only leaves the candidate list.
    candidates = [(f"s{i}", prob) for i, prob in enumerate(posterior) if f"s{i}" != first["stall_id"]]
    expected_id, expected_prob = min(candidates, key=lambda item: (abs(item[1] - 0.5), item[0]))
    second = service.claim_dispatch(session["id"], PatrolStrategy.QUEUE, uuid4(), "k2")
    assert second["stall_id"] == expected_id
    assert second["probability"] == pytest.approx(expected_prob, abs=1e-6)
    assert second["stall_id"] != first["stall_id"]
    assert second["reason"]["rule"] == "closest_to_half"


def test_retry_same_key_returns_same_dispatch(store):
    session = make_session(store)
    actor = uuid4()
    first = service.claim_dispatch(session["id"], PatrolStrategy.STANDBY, actor, "retry-key")
    second = service.claim_dispatch(session["id"], PatrolStrategy.STANDBY, actor, "retry-key")
    assert second["id"] == first["id"]
    assert len(store.dispatch_rows) == 1


def test_concurrent_claims_get_distinct_stalls(store):
    session = make_session(store)
    barrier = threading.Barrier(4)
    results, failures = [], []

    def claim(index):
        try:
            barrier.wait(timeout=5)
            results.append(service.claim_dispatch(
                session["id"], PatrolStrategy.STANDBY, uuid4(), f"concurrent-{index}"))
        except Exception as error:  # noqa: BLE001 - collected for assertion
            failures.append(error)

    threads = [threading.Thread(target=claim, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures
    assert len({row["stall_id"] for row in results}) == 4
    assert len(store.dispatch_rows) == 4


def test_no_stall_available_when_all_on_the_way(store):
    session = make_session(store)
    for index in range(len(PROBS)):
        service.claim_dispatch(session["id"], PatrolStrategy.STANDBY, uuid4(), f"fill-{index}")
    with pytest.raises(Problem) as error:
        service.claim_dispatch(session["id"], PatrolStrategy.STANDBY, uuid4(), "one-too-many")
    assert error.value.status == 409
    assert error.value.code == "no_stall_available"


def test_late_reports_recompute_and_keep_dispatch_snapshot(store):
    session = make_session(store)
    dispatch = service.claim_dispatch(session["id"], PatrolStrategy.STANDBY, uuid4(), "k1")
    snapshot = dispatch["probability"]
    stall = dispatch["stall_id"]
    # A late check record for the stall already on the way is accepted.
    report = service.record_report(session["id"], ReportInput(stall_id=stall, empty=False), uuid4())
    assert report["stall_id"] == stall
    # The dispatched patrol keeps its original assignment and snapshot probability.
    reread = service.read_dispatch(session["id"], dispatch["id"])
    assert reread["stall_id"] == stall
    assert reread["probability"] == snapshot
    assert reread["reason"]["rule"] == "max_empty_probability"
    # Recomputed remaining probabilities shift once the record lands.
    detail = service.session_detail(session["id"])
    current = {row["stall_id"]: row for row in detail["stalls"]}
    assert current[stall]["state"] == "reported_occupied"
    assert current[stall]["probability"] is None
    assert detail["progress"]["empty_remaining"] == 2
    assert detail["progress"]["reported_occupied"] == 1


def test_duplicate_and_conflicting_reports(store):
    session = make_session(store)
    actor = uuid4()
    first = service.record_report(session["id"], ReportInput(stall_id="s0", empty=True), actor)
    again = service.record_report(session["id"], ReportInput(stall_id="s0", empty=True), actor)
    assert again["id"] == first["id"]
    assert len(store.report_rows) == 1
    with pytest.raises(Problem) as error:
        service.record_report(session["id"], ReportInput(stall_id="s0", empty=False), actor)
    assert error.value.status == 409
    assert error.value.code == "report_conflict"
    with pytest.raises(Problem) as error:
        service.record_report(session["id"], ReportInput(stall_id="nope", empty=True), actor)
    assert error.value.status == 404


def test_report_breaching_the_counted_total_is_rejected(store):
    session = make_session(store, empty_total=2)
    # Two stalls remain that must absorb both empties; a third occupied record breaks the total.
    service.record_report(session["id"], ReportInput(stall_id="s0", empty=False), uuid4())
    service.record_report(session["id"], ReportInput(stall_id="s1", empty=False), uuid4())
    service.record_report(session["id"], ReportInput(stall_id="s2", empty=False), uuid4())
    with pytest.raises(Problem) as error:
        service.record_report(session["id"], ReportInput(stall_id="s3", empty=False), uuid4())
    assert error.value.status == 409
    assert error.value.code == "empty_total_breached"


def test_read_dispatch_missing(store):
    session = make_session(store)
    with pytest.raises(Problem) as error:
        service.read_dispatch(session["id"], uuid4())
    assert error.value.status == 404
    with pytest.raises(Problem) as error:
        service.read_dispatch(uuid4(), uuid4())
    assert error.value.status == 404
