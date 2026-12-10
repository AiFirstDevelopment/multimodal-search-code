from mmsearch.check import check, sentences


def test_sentences_split_after_citations():
    assert sentences("The relay is K7. It is labeled START. [p200]") == ["The relay is K7.", "It is labeled START. [p200]"]


def test_passes_when_every_sentence_rests_on_a_seen_page():
    assert check("The relay is K7. It is labeled START. [p200]", seen={200, 597}) == []


def test_fails_on_a_page_no_tool_returned():
    problems = check("It weighs 3.5 pounds. [p609]", seen={591})
    assert problems == [("It weighs 3.5 pounds. [p609]", "cites page 609, which no tool call returned")]


def test_fails_on_a_last_sentence_with_no_citation():
    problems = check("K7 [p200]. It is reliable.", seen={200})
    assert problems == [("It is reliable.", "cites no page")]


def test_a_citation_does_not_reach_back_across_a_paragraph():
    # The answer from runs/ch12-ask-thrust.txt: the first paragraph ends with two sentences that cite nothing,
    # and the next citation is in the second paragraph.
    answer = (
        "At full throttle the descent engine produces 9,870 pounds of thrust. [p1001] The ascent engine produces "
        "3,500 pounds. [p1001] That makes the descent engine at full throttle about 2.8 times as strong as the "
        "ascent engine. This ratio is my own calculation from the two figures.\n\n"
        "The descent engine can be throttled, with a range of 1,050 to 9,870 pounds. [p1002] The ascent engine has "
        "a fixed thrust of 3,500 pounds. [p1002] The ascent propulsion table also lists the ascent engine thrust as "
        "3,500 pounds. [p386]"
    )
    assert check(answer, seen={386, 1001, 1002}) == [
        ("That makes the descent engine at full throttle about 2.8 times as strong as the ascent engine.", "cites no page"),
        ("This ratio is my own calculation from the two figures.", "cites no page"),
    ]
