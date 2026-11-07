

def test_initialism_value_matches_the_words_it_stands_for() -> None:
    from datamate.query.grounding import QuestionText

    assert QuestionText("đơn bán trên sàn thương mại điện tử").mentions_value("Sàn TMĐT")
    assert QuestionText("don ban tren san thuong mai dien tu").mentions_value("Sàn TMĐT")
    assert not QuestionText("đơn bán trên sàn").mentions_value("Sàn TMĐT")
    assert not QuestionText("thu tien mat dau tuan").mentions_value("Sàn TMĐT")


def test_filter_words_inside_a_rulebook_term() -> None:
    from datamate.query.grounding import filter_inside_term

    terms = ["Thu máy cũ", "Bán chạy"]
    assert filter_inside_term("Tổng tiền thu máy cũ của khách 02/2026?", "máy cũ", terms) == "Thu máy cũ"
    assert filter_inside_term("Tổng tiền thu mua máy cũ tháng 6", "máy cũ", terms) == "Thu máy cũ"
    assert filter_inside_term("Đơn có thu lại máy cũ chiếm mấy %?", "Máy cũ", terms) == "Thu máy cũ"
    assert filter_inside_term("06/2025 nhóm máy cũ bán được bao nhiêu tiền?", "máy cũ", terms) is None
