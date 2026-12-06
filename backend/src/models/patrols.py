from uuid import uuid4

from psycopg.types.json import Jsonb


def create_session(conn, run_id, zone, empty_total, roster, actor):
    return conn.execute(
        """INSERT INTO patrol_sessions(id,run_id,zone,empty_total,roster,created_by)
        VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (run_id,zone) DO NOTHING RETURNING *""",
        (uuid4(), run_id, zone, empty_total, Jsonb(roster), actor),
    ).fetchone()


def session(conn, session_id, lock=False):
    statement = "SELECT * FROM patrol_sessions WHERE id=%s"
    if lock:
        statement += " FOR UPDATE"
    return conn.execute(statement, (session_id,)).fetchone()


def sessions_for_run(conn, run_id, limit, offset):
    return conn.execute(
        """SELECT id,run_id,zone,empty_total,created_at FROM patrol_sessions
        WHERE run_id=%s ORDER BY created_at DESC,id DESC LIMIT %s OFFSET %s""",
        (run_id, limit, offset),
    ).fetchall()


def dispatch_by_key(conn, session_id, actor, key):
    return conn.execute(
        "SELECT * FROM patrol_dispatches WHERE session_id=%s AND created_by=%s AND request_key=%s",
        (session_id, actor, key),
    ).fetchone()


def dispatches(conn, session_id):
    return conn.execute(
        "SELECT * FROM patrol_dispatches WHERE session_id=%s ORDER BY created_at,id",
        (session_id,),
    ).fetchall()


def dispatch(conn, session_id, dispatch_id):
    return conn.execute(
        "SELECT * FROM patrol_dispatches WHERE session_id=%s AND id=%s",
        (session_id, dispatch_id),
    ).fetchone()


def insert_dispatch(conn, session_id, stall_id, strategy, probability, reason, key, actor):
    return conn.execute(
        """INSERT INTO patrol_dispatches(id,session_id,stall_id,strategy,probability,reason,request_key,created_by)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *""",
        (uuid4(), session_id, stall_id, strategy, probability, Jsonb(reason), key, actor),
    ).fetchone()


def reports(conn, session_id):
    return conn.execute(
        "SELECT * FROM patrol_reports WHERE session_id=%s ORDER BY created_at,id",
        (session_id,),
    ).fetchall()


def report_for_stall(conn, session_id, stall_id):
    return conn.execute(
        "SELECT * FROM patrol_reports WHERE session_id=%s AND stall_id=%s",
        (session_id, stall_id),
    ).fetchone()


def insert_report(conn, session_id, stall_id, empty, actor):
    return conn.execute(
        """INSERT INTO patrol_reports(id,session_id,stall_id,empty,created_by)
        VALUES (%s,%s,%s,%s,%s) RETURNING *""",
        (uuid4(), session_id, stall_id, empty, actor),
    ).fetchone()
