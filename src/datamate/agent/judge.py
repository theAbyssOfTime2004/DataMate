"""Yes/no check of an agent answer: does its SQL compute what the question asks, as the
cited rulebook row defines it? First-token probabilities, like the ext verifier."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any

_CHOICES = ("yes", "no")

_SYSTEM = """\
You check one SQL query written to answer a question about a Vietnamese shop's records.
Tables: sales_lines / sales_orders hold only the lines / orders that count for revenue
(the rulebook's status rules already applied); orders / order_lines hold every order;
raw_N are the shop's sheets as text cells.
Answer "yes" only when the query computes exactly what the question asks, as the cited
rule defines it: the right measure (money, count, quantity, debt, nights …), the right
table and date column, the asked period, and every condition the question names (each
filter value matched to the data). Answer "no" when anything is missing, different or
only approximated. Answer with one word: yes or no."""


@dataclass(frozen=True)
class JudgeExample:
    question: str
    rule: str
    sql: str
    result: str
    verdict: str


# Invented shops (hotel, salon); none of these are train or public questions.
JUDGE_FEW_SHOTS: tuple[JudgeExample, ...] = (
    JudgeExample(
        question="Khách sạn mình tuần vừa rồi thu tiền phòng hết thảy là mấy?",
        rule="Doanh thu phòng: tổng tiền các phiếu phòng có ngày trả phòng trong kỳ, bỏ phiếu huỷ",
        sql="SELECT SUM(CAST(\"Tiền\" AS BIGINT)) FROM raw_2 WHERE CAST(\"Ngày nhận\" AS DATE) "
        "BETWEEN '2026-04-06' AND '2026-04-12'",
        result="48200000",
        verdict="no",
    ),
    JudgeExample(
        question="Hôm qua tiệm làm được mấy lượt cho khách nữ?",
        rule="Lượt khách: mỗi phiếu dịch vụ là một lượt, kể cả phiếu bảo hành",
        sql="SELECT COUNT(DISTINCT o.order_id) FROM orders o JOIN order_attributes a ON "
        "a.order_id = o.order_id WHERE o.order_date = DATE '2026-04-14' AND a.name = 'Giới tính' "
        "AND a.value = 'Nữ'",
        result="17",
        verdict="yes",
    ),
    JudgeExample(
        question="Tính tới cuối tháng 5/2026 tiệm còn bị khách nợ chừng nào tiền?",
        rule="Khách còn nợ: tiền phiếu ghi sổ trừ các lần khách đã trả, cộng mọi phiếu chưa trả đủ",
        sql="SELECT SUM(line_amount) FROM sales_lines WHERE order_date <= DATE '2026-05-31'",
        result="912400000",
        verdict="no",
    ),
    JudgeExample(
        question="Số phiếu thanh toán qua chuyển khoản trong tháng 3/2026?",
        rule="Đơn chuyển khoản: phiếu có cột thanh toán ghi chuyển khoản hoặc CK",
        sql="SELECT COUNT(*) FROM sales_orders WHERE order_date BETWEEN DATE '2026-03-01' AND "
        "DATE '2026-03-31' AND payment_method = 'transfer'",
        result="214",
        verdict="yes",
    ),
    JudgeExample(
        question="Tuần này loại phòng nào được ở nhiều đêm nhất?",
        rule="Đêm phòng: ngày trả phòng trừ ngày nhận phòng, cộng theo phiếu",
        sql="SELECT \"Loại phòng\" FROM raw_2 GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1",
        result="Phòng đôi",
        verdict="no",
    ),
)


def _content(question: str, as_of: str, rule: str, sql: str, result: str) -> str:
    return (
        f"Question: {question}\nToday: {as_of}\nCited rule: {rule}\nSQL: {sql}\n"
        f"Result: {result}\nDoes the SQL compute exactly what the question asks?"
    )


def judge_probability(
    question: str,
    as_of: datetime.date,
    rule: str,
    sql: str,
    result: str,
    client: Any,
) -> float:
    messages: list[dict[str, str]] = [{"role": "system", "content": _SYSTEM}]
    for ex in JUDGE_FEW_SHOTS:
        messages.append(
            {"role": "user", "content": _content(ex.question, "2026-04-15", ex.rule, ex.sql, ex.result)}
        )
        messages.append({"role": "assistant", "content": ex.verdict})
    messages.append(
        {"role": "user", "content": _content(question, as_of.isoformat(), rule, sql, result[:300])}
    )
    probs = client.chat_choice_probs(messages, list(_CHOICES))
    return float(probs.get("yes", 0.0))
