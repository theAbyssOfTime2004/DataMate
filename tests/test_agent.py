from __future__ import annotations

import datetime
import json

import duckdb
import pytest

from datamate.agent.loop import AgentContext, answer_with_agent, run_agent, same_answer, to_answer
from datamate.agent.tools import AgentDB, SqlRejected, SqlResult, check_sql, date_lines, find_rule
from datamate.rules.model import RuleConfig
from datamate.rules.parse_rulebook import RuleRow
from datamate.scoring.answer import Answer
from datamate.timeres import LunarCalendar

AS_OF = datetime.date(2026, 3, 18)
ROWS = [
    RuleRow(id="r1", section_path="1. Đơn hàng", name="Đơn tính vào doanh thu", text="đơn không huỷ và không trả hàng"),
    RuleRow(id="r2", section_path="6. Theo ngành > Khách sạn", name="Đêm phòng", text="ngày trả phòng trừ ngày nhận phòng"),
]


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute(
        "CREATE TABLE orders (order_id VARCHAR, order_date DATE, order_ts TIMESTAMP, status VARCHAR, "
        "has_return BOOLEAN, customer_key VARCHAR, customer_name VARCHAR, payment_method VARCHAR, "
        "channel VARCHAR, employee_id VARCHAR)"
    )
    c.execute(
        "CREATE TABLE order_lines (order_id VARCHAR, line_no INTEGER, product_key VARCHAR, "
        "product_name VARCHAR, qty DECIMAL(18,4), qty_base DECIMAL(18,4), line_amount BIGINT)"
    )
    c.execute(
        "INSERT INTO orders VALUES "
        "('A', '2026-03-17', NULL, 'completed', FALSE, 'k1', 'An', 'cash', NULL, NULL),"
        "('B', '2026-03-17', NULL, 'cancelled', FALSE, 'k2', 'Bình', 'cash', NULL, NULL),"
        "('C', '2026-03-17', NULL, 'completed', TRUE, 'k1', 'An', 'card', NULL, NULL),"
        "('D', '2026-03-16', NULL, 'completed', FALSE, 'k2', 'Bình', 'card', NULL, NULL)"
    )
    c.execute(
        "INSERT INTO order_lines VALUES ('A', 1, 'x', 'Phòng đơn', 1, 1, 500000),"
        "('B', 1, 'x', 'Phòng đơn', 1, 1, 500000), ('C', 1, 'y', 'Phòng đôi', 2, 2, 1600000),"
        "('D', 1, 'y', 'Phòng đôi', 1, 1, 800000)"
    )
    yield c
    c.close()


def test_check_sql_accepts_select_and_with():
    assert check_sql("SELECT 1;") == "SELECT 1"
    assert check_sql("-- note\nWITH t AS (SELECT 1 AS x) SELECT x FROM t").startswith("WITH")
    assert check_sql("SELECT 'drop; table' AS s") == "SELECT 'drop; table' AS s"


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "SELECT 1; SELECT 2",
        "SELECT * FROM read_csv('x.csv')",
        "WITH t AS (SELECT 1) INSERT INTO orders SELECT * FROM t",
        "ATTACH 'x.db'",
        "",
    ],
)
def test_check_sql_rejects_writes_and_files(sql):
    with pytest.raises(SqlRejected):
        check_sql(sql)


def test_sales_views_apply_revenue_rules(con):
    db = AgentDB(con, RuleConfig())
    try:
        total = db.run("SELECT SUM(line_amount) FROM sales_lines WHERE order_date = DATE '2026-03-17'")
        assert total.rows == [(500000,)]  # cancelled B and returned C are out
        assert db.run("SELECT COUNT(*) FROM sales_orders").rows == [(2,)]
        text = db.describe()
        assert "sales_lines" in text and "order_lines" in text
        assert "completed; cancelled" in text or "cancelled; completed" in text
    finally:
        db.close()
    # The engine's connection has no temp views left behind.
    with pytest.raises(duckdb.Error):
        con.execute("SELECT * FROM sales_lines")


def test_to_answer_shapes():
    rules = RuleConfig()
    one = SqlResult(columns=["v"], rows=[(12.345,)], total=1)
    assert to_answer("percent", one, rules) == Answer(type="percent", answer=12.35)
    assert to_answer("number", SqlResult(["v"], [(1500.5,)], 1), rules).answer == 1501
    assert to_answer("date", SqlResult(["d"], [(datetime.date(2026, 1, 2),)], 1), rules).answer == "2026-01-02"
    assert to_answer("date", SqlResult(["d"], [("2025-09",)], 1), rules).answer == "2025-09"
    assert to_answer("list", SqlResult(["a", "b"], [(9, 3)], 1), rules).answer == [9, 3]
    assert to_answer("list", SqlResult(["n"], [("X",), ("Y",)], 2), rules).answer == ["X", "Y"]
    table = to_answer("table", SqlResult(["khach", "no"], [("An", 5)], 1), rules)
    assert table.answer == {"columns": ["khach", "no"], "rows": [["An", 5]]}
    for bad_type, bad in [("number", SqlResult(["v"], [], 0)), ("number", SqlResult(["v"], [(None,)], 1)),
                          ("number", SqlResult(["v"], [("abc",)], 1)), ("boolean", SqlResult(["v"], [(1,)], 1))]:
        with pytest.raises(ValueError):
            to_answer(bad_type, bad, rules)


def test_same_answer():
    assert same_answer(Answer(type="string", answer="Phòng Đôi"), Answer(type="string", answer="phòng đôi"))
    assert not same_answer(Answer(type="number", answer=1), Answer(type="number", answer=2))
    assert not same_answer(Answer(type="number", answer=1), Answer(type="percent", answer=1))
    assert same_answer(Answer.unanswerable("a"), Answer.unanswerable("b"))


def test_date_lines_follow_rules():
    lines = date_lines(AS_OF, RuleConfig(), LunarCalendar({}))
    joined = "\n".join(lines)
    assert "hôm qua: 2026-03-17" in joined
    assert "tháng này: 2026-03-01 .. 2026-03-18" in joined
    assert "tuần này: 2026-03-16 .. 2026-03-18" in joined  # weeks start on Monday


def test_find_rule():
    assert find_rule("đơn tính vào doanh thu", ROWS) is ROWS[0]
    assert find_rule("Dem phong", ROWS) is ROWS[1]
    assert find_rule("thời tiết", ROWS) is None


class _ScriptClient:
    """Replays JSON actions; one script per agent run (variant)."""

    def __init__(self, scripts):
        self.scripts = [list(s) for s in scripts]
        self.run = -1
        self.seen: list[list[dict]] = []

    def chat_json(self, messages, schema, schema_name, max_tokens=None, required_keys=None):
        if len(messages) == 2:
            self.run += 1
        self.seen.append(list(messages))
        return self.scripts[self.run].pop(0)


def _act(action, sql="", rule="", answer_type="none", reason=""):
    return {"thought": "", "action": action, "sql": sql, "rule": rule, "answer_type": answer_type, "reason": reason}


def _ctx(con):
    return AgentContext(con, RuleConfig(), LunarCalendar({}), list(ROWS))


def test_run_agent_answers_from_its_sql(con):
    sql = "SELECT COUNT(*) FROM sales_orders WHERE order_date = DATE '2026-03-17'"
    client = _ScriptClient([[_act("sql", sql=sql), _act("answer", sql=sql, rule="Đơn tính vào doanh thu", answer_type="number")]])
    run = run_agent("hôm qua có mấy đơn", AS_OF, _ctx(con), client, 0)
    assert run.answer == Answer(type="number", answer=1)
    assert "Result:" in client.seen[1][-1]["content"]


def test_run_agent_needs_a_rule_and_fitting_shape(con):
    sql = "SELECT order_id FROM sales_orders"
    client = _ScriptClient([[
        _act("answer", sql=sql, rule="", answer_type="number"),
        _act("answer", sql=sql, rule="Đơn tính vào doanh thu", answer_type="number"),
        _act("abstain"),
    ]])
    run = run_agent("q", AS_OF, _ctx(con), client, 0)
    assert run.answer.type == "abstain"
    assert "rulebook row" in client.seen[1][-1]["content"]
    assert "does not fit number" in client.seen[2][-1]["content"]


def test_answer_with_agent_needs_agreement(con):
    a = "SELECT COUNT(*) FROM sales_orders"
    b = "SELECT COUNT(*) FROM orders"
    rule = "Đơn tính vào doanh thu"
    agree = _ScriptClient([[_act("answer", sql=a, rule=rule, answer_type="number")]] * 2)
    answer, trace = answer_with_agent("q", AS_OF, _ctx(con), agree, judge_threshold=None)
    assert answer == Answer(type="number", answer=2) and trace["agreed"]
    differ = _ScriptClient([[_act("answer", sql=a, rule=rule, answer_type="number")],
                            [_act("answer", sql=b, rule=rule, answer_type="number")]])
    answer, trace = answer_with_agent("q", AS_OF, _ctx(con), differ, judge_threshold=None)
    assert answer.type == "abstain" and not trace["agreed"]
    # A first run that abstains skips the second.
    quiet = _ScriptClient([[_act("abstain")]])
    answer, trace = answer_with_agent("q", AS_OF, _ctx(con), quiet, judge_threshold=None)
    assert answer.type == "abstain" and len(trace["runs"]) == 1


def test_run_agent_stops_at_max_steps(con):
    client = _ScriptClient([[_act("sql", sql="SELECT 1")] * 3])
    run = run_agent("q", AS_OF, _ctx(con), client, 0, max_steps=3)
    assert run.stop == "max_steps" and run.answer.type == "abstain"
    assert json.loads(client.seen[-1][-2]["content"])["action"] == "sql"


class _JudgedClient(_ScriptClient):
    def __init__(self, scripts, p_yes):
        super().__init__(scripts)
        self.p_yes = p_yes
        self.judged = 0

    def chat_choice_probs(self, messages, choices):
        self.judged += 1
        assert "Cited rule: Đơn tính vào doanh thu" in messages[-1]["content"]
        return {"yes": self.p_yes, "no": 1 - self.p_yes}


def test_judge_gates_agreed_answers(con):
    a = "SELECT COUNT(*) FROM sales_orders"
    script = [[_act("answer", sql=a, rule="Đơn tính vào doanh thu", answer_type="number")]] * 2
    low = _JudgedClient(script, 0.6)
    answer, trace = answer_with_agent("q", AS_OF, _ctx(con), low)
    assert answer.type == "abstain" and trace["judge_p"] == [0.6, 0.6]
    high = _JudgedClient(script, 0.95)
    answer, _ = answer_with_agent("q", AS_OF, _ctx(con), high)
    assert answer == Answer(type="number", answer=2) and high.judged == 2


def test_gate_drops_zero_and_unanswerable(con):
    zero = "SELECT COUNT(*) FROM sales_orders WHERE order_date = DATE '2020-01-01'"
    rule = "Đơn tính vào doanh thu"
    client = _ScriptClient([[_act("answer", sql=zero, rule=rule, answer_type="number")]])
    answer, trace = answer_with_agent("q", AS_OF, _ctx(con), client, judge_threshold=None)
    assert answer.type == "abstain" and len(trace["runs"]) == 1
    client = _ScriptClient([[_act("unanswerable", reason="no column")]])
    answer, _ = answer_with_agent("q", AS_OF, _ctx(con), client, judge_threshold=None)
    assert answer.type == "abstain"
    client = _ScriptClient([[_act("unanswerable", reason="x")], [_act("unanswerable", reason="y")]])
    answer, _ = answer_with_agent("q", AS_OF, _ctx(con), client, judge_threshold=None, allow_unanswerable=True)
    assert answer.type == "unanswerable"


def test_answer_sql_must_read_a_table(con):
    rule = "Đơn tính vào doanh thu"
    client = _ScriptClient([[
        _act("answer", sql="SELECT 2", rule=rule, answer_type="number"),
        _act("answer", sql="SELECT COUNT(*) FROM sales_orders", rule=rule, answer_type="number"),
    ]])
    run = run_agent("q", AS_OF, _ctx(con), client, 0)
    assert run.answer == Answer(type="number", answer=2)
    assert "compute the answer from the tables" in client.seen[1][-1]["content"]


def test_cited_rule_needs_the_exact_name():
    from datamate.agent.tools import cited_rule

    assert cited_rule("Đêm phòng", ROWS) is ROWS[1]
    assert cited_rule("dem phong: ngay tra phong tru ngay nhan phong", ROWS) is ROWS[1]
    assert cited_rule("Đêm", ROWS) is None  # find_rule would guess a row; a citation may not
    assert cited_rule("Đêm phòng khách", ROWS) is None


def test_quoted_identifiers_are_not_keywords():
    assert check_sql('SELECT "Ghi chú set" FROM orders')
    with pytest.raises(SqlRejected):
        check_sql('SELECT 1 FROM orders; SET x = 1')


def test_answer_may_not_read_raw_sheets(con):
    rule = "Đơn tính vào doanh thu"
    client = _ScriptClient([[
        _act("answer", sql="SELECT COUNT(*) FROM raw_1", rule=rule, answer_type="number"),
        _act("answer", sql="SELECT COUNT(*) FROM sales_orders", rule="Đơn tính", answer_type="number"),
        _act("abstain"),
    ]])
    run = run_agent("q", AS_OF, _ctx(con), client, 0)
    assert run.answer.type == "abstain"
    assert "not raw_N sheets" in client.seen[1][-1]["content"]
    assert "exact name" in client.seen[2][-1]["content"]


def test_three_strategies_take_the_majority(con):
    a = "SELECT COUNT(*) FROM sales_orders"
    b = "SELECT COUNT(*) FROM orders"
    rule = "Đơn tính vào doanh thu"
    # Runs 1 and 2 differ; run 3 sides with run 1.
    client = _ScriptClient([[_act("answer", sql=a, rule=rule, answer_type="number")],
                            [_act("answer", sql=b, rule=rule, answer_type="number")],
                            [_act("answer", sql=a, rule=rule, answer_type="number")]])
    answer, trace = answer_with_agent("q", AS_OF, _ctx(con), client, judge_threshold=None,
                                      strategies=(0, 1, 2), min_votes=2)
    assert answer == Answer(type="number", answer=2) and trace["votes"] == [2, 1]
    assert [r["strategy"] for r in trace["runs"]] == [0, 1, 2]
    # Two agreeing runs stop early; an unusable first run still leaves two chances.
    early = _ScriptClient([[_act("abstain")],
                           [_act("answer", sql=a, rule=rule, answer_type="number")],
                           [_act("answer", sql=a, rule=rule, answer_type="number")]])
    answer, trace = answer_with_agent("q", AS_OF, _ctx(con), early, judge_threshold=None,
                                      strategies=(0, 1, 2), min_votes=2)
    assert answer.type == "number" and len(trace["runs"]) == 3
    # Two unusable runs: the third cannot make two votes, so it is not run.
    none = _ScriptClient([[_act("abstain")], [_act("abstain")]])
    answer, trace = answer_with_agent("q", AS_OF, _ctx(con), none, judge_threshold=None,
                                      strategies=(0, 1, 2), min_votes=2)
    assert answer.type == "abstain" and len(trace["runs"]) == 2


def test_judge_checks_only_the_winning_runs(con):
    a = "SELECT COUNT(*) FROM sales_orders"
    b = "SELECT COUNT(*) FROM orders"
    rule = "Đơn tính vào doanh thu"
    client = _JudgedClient([[_act("answer", sql=a, rule=rule, answer_type="number")],
                            [_act("answer", sql=b, rule=rule, answer_type="number")],
                            [_act("answer", sql=a, rule=rule, answer_type="number")]], 0.95)
    answer, trace = answer_with_agent("q", AS_OF, _ctx(con), client, strategies=(0, 1, 2))
    assert answer.type == "number" and client.judged == 2 and len(trace["judge_p"]) == 2


def test_strategy_hint_and_brief_in_prompt(con):
    sql = "SELECT COUNT(*) FROM sales_orders"
    client = _ScriptClient([[_act("answer", sql=sql, rule="Đơn tính vào doanh thu", answer_type="number")]])
    ctx = _ctx(con)
    ctx.brief = "Analyst notes:\n- one order is one room booking"
    run_agent("q", AS_OF, ctx, client, 2)
    system, user = client.seen[0][0]["content"], client.seen[0][1]["content"]
    assert "one room booking" in system and "Work by parts" in user


def test_a_failed_query_sent_again_is_not_rerun(con):
    bad = "SELECT nope FROM orders"
    client = _ScriptClient([[_act("sql", sql=bad), _act("sql", sql="select  NOPE from orders"), _act("abstain")]])
    run_agent("q", AS_OF, _ctx(con), client, 0)
    assert client.seen[1][-1]["content"].startswith("SQL error")
    assert "already ran this exact query" in client.seen[2][-1]["content"]


def test_shop_brief_has_facts_and_notes(con):
    from datamate.agent.brief import make_brief

    class _Notes:
        def chat_json(self, messages, schema, schema_name, max_tokens=None, required_keys=None):
            assert "Data facts:" in messages[1]["content"] and "Đêm phòng" in messages[1]["content"]
            return {"notes": ["Each order is one room booking.", " "]}

    text = make_brief(con, RuleConfig(), [], "# Khách sạn", list(ROWS), _Notes())
    assert "orders: 4 rows" in text and "order_date 2026-03-16..2026-03-17" in text
    assert "status: completed (3), cancelled (1)" in text
    assert "- Each order is one room booking." in text


_NIGHTS = "SELECT order_id, order_date AS event_date, qty AS value, product_name FROM sales_lines"


def test_check_view_keeps_only_working_views(con):
    from datamate.agent.views import MetricView, check_view

    db = AgentDB(con, RuleConfig())
    try:
        good = check_view(db, "m_dem_phong", "Đêm phòng", _NIGHTS + ";")
        assert isinstance(good, MetricView) and good.rows == 2 and good.first_date == "2026-03-16"
        assert "event_date and value" in check_view(db, "m_x", "x", "SELECT order_id FROM orders")
        assert "raw_N" in check_view(db, "m_x", "x", "SELECT 1 AS event_date, 1 AS value FROM raw_1")
        assert "no rows" in check_view(db, "m_x", "x", _NIGHTS + " WHERE FALSE")
        assert "not a date" in check_view(db, "m_x", "x", "SELECT 'abc' AS event_date, 1 AS value FROM orders")
        assert check_view(db, "m_x", "x", "SELECT nope FROM orders").startswith("SQL error")
    finally:
        db.close()


def test_build_views_picks_rows_writes_and_repairs(con):
    from datamate.agent.views import build_views

    class _Client:
        def __init__(self):
            self.calls = []

        def chat_json(self, messages, schema, schema_name, max_tokens=None, required_keys=None):
            self.calls.append(schema_name)
            if schema_name == "metric_rows":
                assert "Đêm phòng" in schema["properties"]["rows"]["items"]["enum"]
                return {"rows": ["Đêm phòng", "Đơn tính vào doanh thu"]}
            if "Đêm phòng" in messages[1]["content"]:
                if len(messages) == 2:  # first try is broken, the repair works
                    return {"sql": "SELECT nope FROM orders", "note": ""}
                assert "does not work" in messages[-1]["content"]
                return {"sql": _NIGHTS, "note": ""}
            return {"sql": "", "note": "cannot"}

    client = _Client()
    views = build_views(con, RuleConfig(), [], None, list(ROWS), client)
    assert [v.name for v in views] == ["m_dem_phong"]
    assert client.calls == ["metric_rows", "metric_view", "metric_view", "metric_view"]


def test_views_reach_the_prompt_the_db_and_the_judge(con):
    from datamate.agent.views import MetricView

    view = MetricView("m_dem_phong", "Đêm phòng", _NIGHTS, ("order_id", "event_date", "value"), 1, "2026-03-17", "2026-03-17")
    ctx = _ctx(con)
    ctx.views = [view]
    sql = "SELECT SUM(value) FROM m_dem_phong WHERE event_date = DATE '2026-03-17'"
    client = _JudgedClient([[_act("answer", sql=sql, rule="Đêm phòng", answer_type="number")]] * 2, 0.95)
    client.chat_choice_probs = lambda messages, choices: (
        {"yes": 0.95, "no": 0.05} if "View m_dem_phong = SELECT" in messages[-1]["content"] else {"yes": 0.0, "no": 1.0}
    )
    answer, trace = answer_with_agent("đêm phòng hôm qua", AS_OF, ctx, client)
    assert answer == Answer(type="number", answer=1)
    assert "m_dem_phong (rule \"Đêm phòng\")" in client.seen[0][0]["content"]


def test_missing_table_error_lists_the_tables(con):
    client = _ScriptClient([[_act("sql", sql="SELECT * FROM bookings"), _act("abstain")]])
    run_agent("q", AS_OF, _ctx(con), client, 0)
    feedback = client.seen[1][-1]["content"]
    assert "does not exist" in feedback and "Tables and views: sales_lines, sales_orders" in feedback
