from __future__ import annotations

from datamate.config import settings
from datamate.rules.known import is_new_row, known_rows, new_rows
from datamate.rules.parse_rulebook import RuleRow, parse_rulebook

KNOWN = {"dem phong": [frozenset("ngay tra phong tru ngay nhan phong".split())]}


def _row(name: str, text: str) -> RuleRow:
    return RuleRow(id=name, section_path="6. Theo ngành", name=name, text=text)


def test_a_row_is_new_by_name_or_by_definition() -> None:
    assert not is_new_row(_row("Đêm phòng", "ngày trả phòng trừ ngày nhận phòng"), KNOWN)
    assert not is_new_row(_row("ĐÊM PHÒNG", "Ngày trả phòng trừ ngày nhận phòng."), KNOWN)
    assert is_new_row(_row("Đêm phòng", "số đêm khách ở, tính cả đêm miễn phí theo gói khuyến mãi"), KNOWN)
    assert is_new_row(_row("Lượt giặt", "mỗi phiếu giặt là một lượt"), KNOWN)
    assert new_rows([_row("Lượt giặt", "x"), _row("Đêm phòng", "ngày trả phòng trừ ngày nhận phòng")], KNOWN) == [
        _row("Lượt giặt", "x")
    ]


def test_without_known_rows_nothing_is_new() -> None:
    assert not is_new_row(_row("Lượt giặt", "x"), {})


def test_the_train_rulebook_has_no_new_rows() -> None:
    path = settings.split_dir("train") / "rulebook.md"
    if not path.is_file() or not known_rows():
        return  # data not on this machine
    assert new_rows(parse_rulebook(path)) == []
