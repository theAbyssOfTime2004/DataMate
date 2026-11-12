from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd

from datamate.io.profile import profile_business
from datamate.io.raw import read_business
from datamate.mapping import infer_mapping
from datamate.mapping.join_keys import find_join_fix, join_ok
from datamate.mapping.validate import walk_in_label_group

from tests.test_mapping_infer import FakeClient

ORDER_IDS = [f"HD{i:03d}" for i in range(1, 21)]


def _orders() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Mã HĐ": ORDER_IDS,
            "Mã KH": [f"KH{i % 4}" for i in range(20)],  # repeats: not an id
            "Giờ": [f"2026-01-01 08:{i:02d}" for i in range(20)],  # distinct, but no line uses it
        }
    )


def _lines() -> pd.DataFrame:
    ids = [oid for oid in ORDER_IDS for _ in range(2)]
    return pd.DataFrame(
        {
            "Mã dòng": [f"L{i:03d}" for i in range(len(ids))],  # one per line
            "Số HĐ": ids,
            "SL": ["1"] * len(ids),
        }
    )


def test_wrong_line_key_is_replaced_and_the_orders_key_kept() -> None:
    fix = find_join_fix(_orders(), _lines(), "Mã HĐ", "Mã dòng")
    assert fix is not None
    assert (fix.orders_column, fix.lines_column) == ("Mã HĐ", "Số HĐ")
    assert fix.orders_without_lines == 0 and fix.orphan_line_orders == 0


def test_wrong_orders_key_is_replaced_and_the_line_key_kept() -> None:
    fix = find_join_fix(_orders(), _lines(), "Giờ", "Số HĐ")
    assert fix is not None
    assert (fix.orders_column, fix.lines_column) == ("Mã HĐ", "Số HĐ")


def test_both_keys_wrong_finds_the_pair() -> None:
    fix = find_join_fix(_orders(), _lines(), "Mã KH", "SL")
    assert fix is not None
    assert (fix.orders_column, fix.lines_column) == ("Mã HĐ", "Số HĐ")


def test_ids_are_compared_as_the_etl_reads_them() -> None:
    lines = _lines()
    lines["Số HĐ"] = [f"  {v} " for v in lines["Số HĐ"]]  # padded cells
    assert join_ok(_orders(), "Mã HĐ", lines, "Số HĐ")


def test_no_pair_that_joins_gives_none() -> None:
    lines = _lines().drop(columns=["Số HĐ"])
    assert find_join_fix(_orders(), lines, "Mã HĐ", "Mã dòng") is None


def test_two_different_keys_that_join_equally_well_are_ambiguous() -> None:
    lines = _lines()
    # Two candidate line columns, each missing a different single order (5% each).
    lines["Số HĐ"] = [v if v != "HD001" else "HD002" for v in lines["Số HĐ"]]
    lines["Mã chứng từ"] = [v if v != "HD003" else "HD004" for v in _lines()["Số HĐ"]]
    assert find_join_fix(_orders(), lines, "Mã HĐ", "Mã dòng") is None


def test_a_key_copied_to_a_second_column_is_not_ambiguous() -> None:
    lines = _lines()
    lines["Mã HĐ (bản sao)"] = lines["Số HĐ"]
    fix = find_join_fix(_orders(), lines, "Mã HĐ", "Mã dòng")
    assert fix is not None and fix.orders_column == "Mã HĐ"
    assert fix.lines_column in {"Số HĐ", "Mã HĐ (bản sao)"}


def _write_shop(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Shop\n", encoding="utf-8")
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Sheet1"
    ws.append(["Mã HĐ", "Ngày bán", "Trạng thái", "Tổng tiền hàng"])
    ws.append(["ORD01", "01/08/2026", "Đã xong", "110.000đ"])
    ws.append(["ORD02", "02/08/2026", "Đã xong", "50.000đ"])
    ws.append(["ORD03", "03/08/2026", "Đã xong", "30.000đ"])
    wb.save(tmp_path / "HoaDon.xlsx")
    wb.close()
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Sheet1"
    ws.append(["Mã dòng", "Số HĐ", "Tên món", "SL", "Đơn giá", "Thành tiền"])
    ws.append(["D1", "ORD01", "Cà phê sữa", "2", "30.000đ", "60.000đ"])
    ws.append(["D2", "ORD01", "Bánh ngọt", "1", "50.000đ", "50.000đ"])
    ws.append(["D3", "ORD02", "Trà đào", "1", "50.000đ", "50.000đ"])
    ws.append(["D4", "ORD03", "Trà đá", "1", "30.000đ", "30.000đ"])
    wb.save(tmp_path / "ChiTiet.xlsx")
    wb.close()


def test_infer_mapping_repairs_a_wrong_line_key_without_asking_again(tmp_path: Path) -> None:
    _write_shop(tmp_path)
    raw = read_business(tmp_path)
    profile = profile_business(raw)
    orders = {
        "order_id": "Mã HĐ",
        "order_date": "Ngày bán",
        "order_ts": None,
        "status": "Trạng thái",
        "customer_id": None,
        "customer_name": None,
        "payment_method": None,
        "channel": None,
        "employee_id": None,
        "order_subtotal": "Tổng tiền hàng",
        "order_discount": None,
        "shipping_fee": None,
        "order_payable": None,
    }
    lines = {
        "order_id": "Mã dòng",  # wrong: a per-line id, not the order id
        "line_no": None,
        "product_id": None,
        "product_name": "Tên món",
        "qty": "SL",
        "unit": None,
        "qty_base": None,
        "unit_price": "Đơn giá",
        "line_discount": None,
        "line_amount": "Thành tiền",
        "cost_per_unit": None,
    }
    fake = FakeClient(
        {
            "step_a_table_roles": [
                {
                    "tables": [
                        {"table": "ChiTiet.xlsx!Sheet1", "entity": "order_lines"},
                        {"table": "HoaDon.xlsx!Sheet1", "entity": "orders"},
                    ],
                    "orders_source": "own_table",
                }
            ],
            # One answer each: a re-ask would find no scripted answer and fail the test.
            "step_b_order_lines": [lines],
            "step_b_orders": [orders],
            "step_c_status_map": [{"Đã xong": "completed"}],
            "step_d_customers_returns": [{"walk_in_values": [], "return_rule": "status"}],
        }
    )
    res = infer_mapping(raw, profile, fake)
    assert res.errors == []
    assert res.mapping is not None
    assert res.mapping.tables["order_lines"].columns["order_id"] == "Số HĐ"
    assert not any(i.severity == "error" for i in res.issues)
    assert any("join key repaired" in i.message for i in res.issues)
    assert len([c for c in fake.calls if c["schema_name"] == "step_b_order_lines"]) == 1


def _ok_answers(lines_order_id: str = "Số HĐ") -> dict:
    orders = {
        "order_id": "Mã HĐ", "order_date": "Ngày bán", "order_ts": None, "status": "Trạng thái",
        "customer_id": None, "customer_name": None, "payment_method": None, "channel": None,
        "employee_id": None, "order_subtotal": "Tổng tiền hàng", "order_discount": None,
        "shipping_fee": None, "order_payable": None,
    }
    lines = {
        "order_id": lines_order_id, "line_no": None, "product_id": None, "product_name": "Tên món",
        "qty": "SL", "unit": None, "qty_base": None, "unit_price": "Đơn giá",
        "line_discount": None, "line_amount": "Thành tiền", "cost_per_unit": None,
    }
    return {"orders": orders, "lines": lines}


def _roles() -> list[dict]:
    return [
        {
            "tables": [
                {"table": "ChiTiet.xlsx!Sheet1", "entity": "order_lines"},
                {"table": "HoaDon.xlsx!Sheet1", "entity": "orders"},
            ],
            "orders_source": "own_table",
        }
    ]


def test_join_error_is_put_on_the_line_step_when_the_orders_key_is_clean(tmp_path: Path) -> None:
    from datamate.mapping import validate_mapping

    _write_shop(tmp_path)
    raw = read_business(tmp_path)
    answers = _ok_answers()
    fake = FakeClient(
        {
            "step_a_table_roles": _roles(),
            "step_b_order_lines": [answers["lines"]],
            "step_b_orders": [answers["orders"]],
            "step_c_status_map": [{"Đã xong": "completed"}],
            "step_d_customers_returns": [{"walk_in_values": [], "return_rule": "status"}],
        }
    )
    mapping = infer_mapping(raw, profile_business(raw), fake).mapping
    assert mapping is not None
    bad_lines = mapping.tables["order_lines"].model_copy(
        update={"columns": {**mapping.tables["order_lines"].columns, "order_id": "Mã dòng"}}
    )
    bad = mapping.model_copy(update={"tables": {**mapping.tables, "order_lines": bad_lines}})
    issues, _canon = validate_mapping(raw, bad)
    join = [i for i in issues if i.message.startswith("Join key mismatch")]
    assert join and join[0].step == "B_order_lines"


def test_one_column_for_two_fields_drops_the_optional_one(tmp_path: Path) -> None:
    _write_shop(tmp_path)
    raw = read_business(tmp_path)
    answers = _ok_answers()
    dup_orders = {**answers["orders"], "order_subtotal": "Tổng tiền hàng", "order_payable": "Tổng tiền hàng"}
    fake = FakeClient(
        {
            "step_a_table_roles": _roles(),
            "step_b_order_lines": [answers["lines"]],
            # The re-ask keeps the same duplicate: the optional field is dropped, not the shop.
            "step_b_orders": [dup_orders, dup_orders],
            "step_c_status_map": [{"Đã xong": "completed"}],
            "step_d_customers_returns": [{"walk_in_values": [], "return_rule": "status"}],
        }
    )
    res = infer_mapping(raw, profile_business(raw), fake)
    assert res.errors == []
    assert res.mapping is not None
    cols = res.mapping.tables["orders"].columns
    assert cols.get("order_subtotal") == "Tổng tiền hàng" and "order_payable" not in cols
    assert "orders.order_payable" in res.mapping.quarantined
    assert not any(i.severity == "error" for i in res.issues)


def test_more_than_three_walk_in_labels_keeps_the_three_most_frequent(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Shop\n", encoding="utf-8")
    names = ["Khách lẻ"] * 5 + ["Khách vãng lai"] * 4 + ["Lẻ"] * 3 + ["Anh Tuấn"] * 2 + ["Chị Mai"]
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Sheet1"
    ws.append(["Mã HĐ", "Ngày bán", "Khách", "Trạng thái", "Tổng tiền hàng"])
    for i, name in enumerate(names, start=1):
        ws.append([f"ORD{i:02d}", "01/08/2026", name, "Đã xong", "30.000đ"])
    wb.save(tmp_path / "HoaDon.xlsx")
    wb.close()
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Sheet1"
    ws.append(["Số HĐ", "Tên món", "SL", "Đơn giá", "Thành tiền"])
    for i in range(1, len(names) + 1):
        ws.append([f"ORD{i:02d}", "Trà đá", "1", "30.000đ", "30.000đ"])
    wb.save(tmp_path / "ChiTiet.xlsx")
    wb.close()
    raw = read_business(tmp_path)
    answers = _ok_answers()
    orders = {**answers["orders"], "customer_name": "Khách"}
    fake = FakeClient(
        {
            "step_a_table_roles": _roles(),
            "step_b_order_lines": [answers["lines"]],
            "step_b_orders": [orders],
            "step_c_status_map": [{"Đã xong": "completed"}],
            "step_d_customers_returns": [
                {"walk_in_values": ["Chị Mai", "Lẻ", "Khách vãng lai", "Khách lẻ", "Anh Tuấn"],
                 "return_rule": "status"}
            ],
        }
    )
    res = infer_mapping(raw, profile_business(raw), fake)
    assert res.errors == []
    assert res.mapping is not None
    assert sorted(res.mapping.walk_in_values) == ["Khách lẻ", "Khách vãng lai", "Lẻ"]


def test_spellings_of_one_walk_in_label_count_once() -> None:
    group = walk_in_label_group(["lẻ", "kl", "khách lẻ", "Khách lẻ"])
    assert len(set(group.values())) == 2
    assert group["kl"] == group["Khách lẻ"] == group["khách lẻ"]
    assert len(set(walk_in_label_group(["Khách lẻ", "Vãng lai", "Lẻ", "Anh Tuấn"]).values())) == 4


def test_walk_in_cap_never_drops_a_spelling_of_a_kept_label(tmp_path: Path) -> None:
    # The shop writes one walk-in label four ways; the least frequent spelling ("lẻ")
    # used to be cut by the 3-label cap and was then counted as a real customer.
    (tmp_path / "README.md").write_text("# Shop\n", encoding="utf-8")
    names = ["kl"] * 6 + ["khách lẻ"] * 5 + ["Khách lẻ"] * 4 + ["lẻ"] * 3 + ["Anh Tuấn"] * 2
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Sheet1"
    ws.append(["Mã HĐ", "Ngày bán", "Khách", "Trạng thái", "Tổng tiền hàng"])
    for i, name in enumerate(names, start=1):
        ws.append([f"ORD{i:02d}", "01/08/2026", name, "Đã xong", "30.000đ"])
    wb.save(tmp_path / "HoaDon.xlsx")
    wb.close()
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Sheet1"
    ws.append(["Số HĐ", "Tên món", "SL", "Đơn giá", "Thành tiền"])
    for i in range(1, len(names) + 1):
        ws.append([f"ORD{i:02d}", "Trà đá", "1", "30.000đ", "30.000đ"])
    wb.save(tmp_path / "ChiTiet.xlsx")
    wb.close()
    raw = read_business(tmp_path)
    answers = _ok_answers()
    orders = {**answers["orders"], "customer_name": "Khách"}
    fake = FakeClient(
        {
            "step_a_table_roles": _roles(),
            "step_b_order_lines": [answers["lines"]],
            "step_b_orders": [orders],
            "step_c_status_map": [{"Đã xong": "completed"}],
            "step_d_customers_returns": [
                {"walk_in_values": ["lẻ", "kl", "khách lẻ", "Khách lẻ"], "return_rule": "status"}
            ],
        }
    )
    res = infer_mapping(raw, profile_business(raw), fake)
    assert res.errors == []
    assert res.mapping is not None
    assert res.mapping.walk_in_values == ["lẻ", "kl", "khách lẻ", "Khách lẻ"]
