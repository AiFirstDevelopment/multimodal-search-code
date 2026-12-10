from mmsearch import page_tools, storage
from mmsearch.corpus import catalogue


def test_catalogue_has_pages_then_chart_and_slide():
    kinds = [e["kind"] for e in catalogue()]
    assert len(kinds) == 42 and kinds[-2:] == ["chart", "slide"]


def test_png_images_are_sent_as_png():
    assert storage.key_for(1001) == "other/chart.png"
    assert page_tools.image_block("other/chart.png")["source"]["media_type"] == "image/png"
