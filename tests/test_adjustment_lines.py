from __future__ import annotations

from decimal import Decimal

import pandas as pd

from datamate.etl.build import split_adjustment_lines


def _line(order: str, key: str, name: str, amount: int, qty: int | None = 1) -> dict[str, object]:
    return {
        "order_id": order,
        "product_key": key,
        "product_name": name,
        "line_amount": Decimal(amount),
        "qty": None if qty is None else Decimal(qty),
    }


def test_voucher_lines_leave_the_goods() -> None:
    catalog = pd.DataFrame({"product_key": ["p1"], "product_name": ["Tã dán size M"]})
    lines = [
        _line("o1", "p1", "Tã dán size M", 300000),
        _line("o1", "x1", "Voucher", -10000),
        _line("o2", "p1", "Tã dán size M", -150000),  # a returned item stays a goods line
        _line("o2", "x2", "Quà tặng", 0),  # never negative: not a discount
        _line("o2", "x3", "Phí ship", 25000, qty=None),  # no quantity ever: an order fee
    ]
    kept, moved = split_adjustment_lines(lines, catalog)
    assert [line["product_name"] for line in kept] == ["Tã dán size M", "Tã dán size M", "Quà tặng"]
    assert moved == [
        {"order_id": "o1", "label": "Voucher", "amount": Decimal(10000)},
        {"order_id": "o2", "label": "Phí ship", "amount": Decimal(25000)},
    ]


def test_without_a_catalog_nothing_moves() -> None:
    lines = [_line("o1", "x1", "Voucher", -10000)]
    kept, moved = split_adjustment_lines(lines, pd.DataFrame(columns=["product_key"]))
    assert kept == lines and moved == []


def test_quarantined_fields_turn_unanswerable_into_abstain() -> None:
    from datamate.systems.pipeline import quarantine_hit

    assert quarantine_hit("shop does not record payment_method", ["orders.payment_method"])
    assert quarantine_hit("shop does not record purchases.total_amount", ["purchases"])
    assert not quarantine_hit("shop does not record category", ["orders.payment_method"])
    assert not quarantine_hit("period lies entirely outside the shop's data", ["debts"])


def test_item_and_addons_in_one_cell_become_lines() -> None:
    from datamate.etl.build import split_combined_items

    base = {"order_id": "o1", "product_id": None, "unit": "ly", "line_discount": None, "cost_per_unit": None}
    lines = [
        {**base, "product_name": "Trà chanh (M) + 2 Trân châu đen (14.000đ)", "qty": Decimal(3),
         "qty_base": Decimal(3), "unit_price": 26000, "line_amount": 92000, "line_no": 1},
        {**base, "product_name": "Topping Trân châu đen", "qty": Decimal(1), "qty_base": Decimal(1),
         "unit_price": 7000, "line_amount": 7000, "line_no": 2},
        # An add-on the shop never sells alone stays inside the cell.
        {**base, "product_name": "Combo A + Bánh lạ (5.000đ)", "qty": Decimal(1), "qty_base": Decimal(1),
         "unit_price": 30000, "line_amount": 30000, "line_no": 3},
    ]
    out, split = split_combined_items(lines)
    assert split == 1
    names = [(line["product_name"], line["qty"], line["line_amount"]) for line in out]
    assert names[:2] == [
        ("Trà chanh (M)", Decimal(3), 78000),
        ("Topping Trân châu đen", Decimal(2), 14000),
    ]
    assert out[-1]["product_name"] == "Combo A + Bánh lạ (5.000đ)"


def test_readme_unit_conversions() -> None:
    from datamate.etl.build import readme_unit_conversions

    readme = "\n".join(
        [
            "- Pepsi 330ml: 1 lốc = 6 lon",
            "- Gạo ST25: 1 bao 25kg = 25 kg",
            "- **Hàng theo bó**: Ống PVC D32 cây 4m, Ống PVC D50 cây 4m bán theo bó, 1 bó = 10 cây.",
            "- Dữ liệu có đến hết 10/06/2026.",
        ]
    )
    names = ["Pepsi 330ml", "Gạo ST25", "Ống PVC D32 cây 4m", "Ống PVC D50 cây 4m", "Ống PVC D90 cây 4m"]
    got = {(n, u, int(f), b) for n, u, f, b in readme_unit_conversions(readme, names)}
    assert got == {
        ("Pepsi 330ml", "lốc", 6, "lon"),
        ("Gạo ST25", "bao 25kg", 25, "kg"),
        ("Ống PVC D32 cây 4m", "bó", 10, "cây"),
        ("Ống PVC D50 cây 4m", "bó", 10, "cây"),
    }


def test_factor_written_in_a_middle_unit_is_chained() -> None:
    from datamate.etl.build import _chain_factors

    rows = [
        {"product_key": "p", "unit": "vỉ", "base_unit": "viên", "factor": Decimal(12), "_in_unit": None},
        {"product_key": "p", "unit": "hộp", "base_unit": "viên", "factor": Decimal(15), "_in_unit": "vỉ"},
        {"product_key": "q", "unit": "hộp", "base_unit": "viên", "factor": Decimal(180), "_in_unit": "viên"},
    ]
    _chain_factors(rows)
    assert [row["factor"] for row in rows] == [12, 180, 180]


def test_catalog_short_forms_name_the_lines() -> None:
    from datamate.etl.build import catalog_aliases

    catalog = [
        {"Ghi tắt": "CL 9D", "Tên hàng": "Cường lực 9D iPhone", "Loại": "phụ kiện"},
        {"Ghi tắt": "Sạc 20W", "Tên hàng": "Củ sạc nhanh 20W Type-C", "Loại": "phụ kiện"},
        {"Ghi tắt": "IP13 cũ", "Tên hàng": "iPhone 13 128GB cũ", "Loại": "máy cũ"},
    ]
    labels = ["CL 9D", "Sạc 20W", "Củ sạc nhanh 20W Type-C", "cl 9d"]
    aliases = catalog_aliases(catalog, "Tên hàng", labels)
    assert aliases["cl 9d"] == "Cường lực 9D iPhone"
    # Labels that already are catalog names need no alias column.
    assert catalog_aliases(catalog, "Tên hàng", ["Cường lực 9D iPhone"]) == {}


def test_other_spellings_of_the_same_formats() -> None:
    from datamate.etl.build import _chain_factors, readme_unit_conversions, split_combined_items

    base = {"order_id": "o1", "product_id": None, "unit": "ly", "line_discount": None, "cost_per_unit": None}
    lines = [
        {**base, "product_name": "Trà chanh (M) & Trân châu đen (7.000)", "qty": Decimal(1),
         "qty_base": Decimal(1), "unit_price": 26000, "line_amount": 33000, "line_no": 1},
        {**base, "product_name": "Topping Trân châu đen", "qty": Decimal(1), "qty_base": Decimal(1),
         "unit_price": 7000, "line_amount": 7000, "line_no": 2},
        {**base, "product_name": "Cà phê kem muối (M)", "qty": Decimal(1), "qty_base": Decimal(1),
         "unit_price": 30000, "line_amount": 30000, "line_no": 3},
    ]
    out, split = split_combined_items(lines)
    assert split == 1 and out[0]["product_name"] == "Trà chanh (M)"
    rows = [
        {"product_key": "p", "unit": "vỉ", "base_unit": "viên", "factor": Decimal(12), "_in_unit": None},
        {"product_key": "p", "unit": "hộp", "base_unit": "viên", "factor": Decimal(15), "_in_unit": "vi"},
    ]
    _chain_factors(rows)
    assert rows[1]["factor"] == 180
    got = readme_unit_conversions("  - Xi măng PCB40: 1 tấn gồm 20 bao", ["Xi măng PCB40"])
    assert [(n, u, int(f), b) for n, u, f, b in got] == [("Xi măng PCB40", "tấn", 20, "bao")]


def test_addon_money_in_any_format_and_unsplit_cells_are_counted() -> None:
    from datamate.etl.build import split_combined_items

    base = {"order_id": "o1", "product_id": None, "unit": "ly", "line_discount": None, "cost_per_unit": None}
    lines = [
        {**base, "product_name": "Trà chanh (M) + Trân châu đen (7k)", "qty": Decimal(1),
         "qty_base": Decimal(1), "unit_price": 26000, "line_amount": 33000, "line_no": 1},
        {**base, "product_name": "Topping Trân châu đen", "qty": Decimal(1), "qty_base": Decimal(1),
         "unit_price": 7000, "line_amount": 7000, "line_no": 2},
        {**base, "product_name": "Trà chanh (M)", "qty": Decimal(1), "qty_base": Decimal(1),
         "unit_price": 26000, "line_amount": 26000, "line_no": 3},
        # Add-on money the parser cannot read: the cell stays and is reported.
        {**base, "product_name": "Trà chanh (M) + Trân châu đen (một phần)", "qty": Decimal(1),
         "qty_base": Decimal(1), "unit_price": 26000, "line_amount": 33000, "line_no": 4},
    ]
    unsplit: set[str] = set()
    out, split = split_combined_items(lines, unsplit)
    assert split == 1 and out[0]["product_name"] == "Trà chanh (M)" and out[1]["line_amount"] == 7000
    assert unsplit == {"Trà chanh (M) + Trân châu đen (một phần)"}


def test_per_product_answers_are_recognised() -> None:
    from datamate.systems.pipeline import _per_product

    assert _per_product({"ext_family": "top_products"})
    assert _per_product({"spec": {"kind": "value", "query": {"filters": {"category": ["trà"]}}}})
    assert not _per_product({"spec": {"kind": "value", "query": {"filters": {"category": []}}}})
