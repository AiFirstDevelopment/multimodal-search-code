from mmsearch.corpus import ocr_text


def test_ocr_has_all_pages():
    assert len(ocr_text()) == 40
    assert len(ocr_text(kinds=("text",))) == 3


def test_ocr_of_page_200_misses_k7():
    # The relay's label is printed on the diagram, but the OCR did not read it.
    assert "K7" not in ocr_text()["200"]
