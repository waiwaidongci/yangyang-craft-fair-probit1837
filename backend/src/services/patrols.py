from src.database import pool
from src.domain.contract import PRIMARY_OUTPUT
from src.domain.numeric import number
from src.domain.patrol import choose_stall, dispatch_reason, posterior_empty, total_feasible
from src.enums import Verdict
from src.errors import Problem
from src.models import audit, patrols, reviews, runs


def _roster(run):
    """Snapshot the approved predictions as independent per-stall empty probabilities."""
    records = run["report"]["artifact"]["records"]
    return [{"stall_id": row["id"], "probability": row[PRIMARY_OUTPUT]} for row in records]


def _require_approved_run(conn, run_id):
    run = runs.retrieve(conn, run_id)
    if run is None:
        raise Problem(404, "run_missing", "Run was not found.")
    review = reviews.retrieve(conn, run_id)
    if review is None or review["verdict"] != Verdict.APPROVE:
        raise Problem(409, "patrol_not_approved", "Patrol dispatch requires reviewer approval.")
    return run


def _remaining(session, reports):
    """Split the roster into checked stalls and the still-uncounted remainder."""
    known = {report["stall_id"]: report["empty"] for report in reports}
    open_slots = [slot for slot in session["roster"] if slot["stall_id"] not in known]
    empty_remaining = session["empty_total"] - sum(1 for empty in known.values() if empty)
    return known, open_slots, empty_remaining


def _posterior_by_stall(open_slots, empty_remaining):
    """Recompute remaining-stall probabilities under the counted total.

    Stalls with a patrol still on the way stay in this ensemble; they are
    only excluded from the candidate list when a new dispatch is picked.
    """
    probs = [slot["probability"] for slot in open_slots]
    if not total_feasible(probs, empty_remaining):
        raise Problem(409, "empty_total_breached",
                      "Logged stall checks contradict the counted empty-stall total.")
    posterior = posterior_empty(probs, empty_remaining)
    return {slot["stall_id"]: number(prob) for slot, prob in zip(open_slots, posterior)}


def create_session(run_id, data, actor_id):
    with pool.connection() as conn:
        run = _require_approved_run(conn, run_id)
        roster = _roster(run)
        probs = [slot["probability"] for slot in roster]
        if not total_feasible(probs, data.empty_total):
            raise Problem(422, "empty_total_inconsistent",
                          "The counted empty-stall total is inconsistent with the approved predictions.")
        session = patrols.create_session(conn, run_id, data.zone, data.empty_total, roster, actor_id)
        if session is None:
            raise Problem(409, "patrol_session_exists", "This zone already has a patrol session for the run.")
        audit.record(conn, actor_id, "patrol.session_created", session["id"],
                     {"run_id": str(run_id), "zone": data.zone, "empty_total": data.empty_total})
        return session


def claim_dispatch(session_id, strategy, actor_id, key):
    with pool.connection() as conn:
        # The session row lock serializes claims, so concurrent patrols get different stalls.
        session = patrols.session(conn, session_id, lock=True)
        if session is None:
            raise Problem(404, "patrol_session_missing", "Patrol session was not found.")
        # A retried request key returns the original dispatch instead of sending a second patrol.
        existing = patrols.dispatch_by_key(conn, session_id, actor_id, key)
        if existing is not None:
            return existing
        reports = patrols.reports(conn, session_id)
        known, open_slots, empty_remaining = _remaining(session, reports)
        posterior = _posterior_by_stall(open_slots, empty_remaining)
        # Dispatches are never rerouted: a stall with a patrol on the way keeps its assignment.
        dispatched = {row["stall_id"] for row in patrols.dispatches(conn, session_id)}
        candidates = [(slot["stall_id"], posterior[slot["stall_id"]])
                      for slot in open_slots if slot["stall_id"] not in dispatched]
        if not candidates:
            raise Problem(409, "no_stall_available",
                          "Every unchecked stall already has a patrol on the way.")
        chosen, runner_up = choose_stall(candidates, strategy.value)
        reason = dispatch_reason(
            strategy.value, chosen, runner_up,
            empty_total=session["empty_total"], empty_remaining=empty_remaining,
            open_stalls=len(open_slots), candidates=len(candidates), reports=len(known),
        )
        row = patrols.insert_dispatch(conn, session_id, chosen[0], strategy.value,
                                      chosen[1], reason, key, actor_id)
        audit.record(conn, actor_id, "patrol.dispatch_claimed", row["id"],
                     {"session_id": str(session_id), "stall_id": chosen[0], "strategy": strategy.value})
        return row


def record_report(session_id, data, actor_id):
    with pool.connection() as conn:
        # Late check records still serialize with claims on the same session row lock.
        session = patrols.session(conn, session_id, lock=True)
        if session is None:
            raise Problem(404, "patrol_session_missing", "Patrol session was not found.")
        roster_ids = {slot["stall_id"] for slot in session["roster"]}
        if data.stall_id not in roster_ids:
            raise Problem(404, "stall_missing", "The stall is not part of this session's roster.")
        existing = patrols.report_for_stall(conn, session_id, data.stall_id)
        if existing is not None:
            if existing["empty"] == data.empty:
                return existing
            raise Problem(409, "report_conflict", "A different check result is already logged for this stall.")
        reports = patrols.reports(conn, session_id)
        known, open_slots, empty_remaining = _remaining(session, reports)
        # Only totals consistent with the gate count may drive dispatches: fold this
        # late record in and re-verify the remaining stalls can still reach the total.
        remaining_after = [slot for slot in open_slots if slot["stall_id"] != data.stall_id]
        still_empty = empty_remaining - (1 if data.empty else 0)
        if not total_feasible([slot["probability"] for slot in remaining_after], still_empty):
            raise Problem(409, "empty_total_breached",
                          "This check contradicts the counted empty-stall total.")
        row = patrols.insert_report(conn, session_id, data.stall_id, data.empty, actor_id)
        audit.record(conn, actor_id, "patrol.report_recorded", row["id"],
                     {"session_id": str(session_id), "stall_id": data.stall_id, "empty": data.empty})
        return row


def session_detail(session_id):
    with pool.connection() as conn:
        session = patrols.session(conn, session_id)
        if session is None:
            raise Problem(404, "patrol_session_missing", "Patrol session was not found.")
        dispatches = patrols.dispatches(conn, session_id)
        reports = patrols.reports(conn, session_id)
    known, open_slots, empty_remaining = _remaining(session, reports)
    posterior = _posterior_by_stall(open_slots, empty_remaining)
    in_flight = {row["stall_id"] for row in dispatches} - known.keys()
    stalls = []
    for slot in session["roster"]:
        stall_id = slot["stall_id"]
        if stall_id in known:
            state = "reported_empty" if known[stall_id] else "reported_occupied"
            stalls.append({"stall_id": stall_id, "state": state, "probability": None})
        elif stall_id in in_flight:
            stalls.append({"stall_id": stall_id, "state": "in_flight", "probability": posterior[stall_id]})
        else:
            stalls.append({"stall_id": stall_id, "state": "open", "probability": posterior[stall_id]})
    progress = {
        "empty_total": session["empty_total"],
        "empty_remaining": empty_remaining,
        "reported_empty": sum(1 for empty in known.values() if empty),
        "reported_occupied": sum(1 for empty in known.values() if not empty),
        "in_flight": len(in_flight),
        "open_stalls": len(open_slots) - len(in_flight),
    }
    return {**session, "progress": progress, "stalls": stalls,
            "dispatches": dispatches, "reports": reports}


def read_dispatch(session_id, dispatch_id):
    with pool.connection() as conn:
        if patrols.session(conn, session_id) is None:
            raise Problem(404, "patrol_session_missing", "Patrol session was not found.")
        row = patrols.dispatch(conn, session_id, dispatch_id)
    if row is None:
        raise Problem(404, "dispatch_missing", "Dispatch was not found in this session.")
    return row


def list_sessions(run_id, limit, offset):
    with pool.connection() as conn:
        if runs.retrieve(conn, run_id) is None:
            raise Problem(404, "run_missing", "Run was not found.")
        return patrols.sessions_for_run(conn, run_id, limit, offset)
