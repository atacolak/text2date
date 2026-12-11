"""Turkish data must preserve meaning through the existing numeric augmenter.

These regressions cover failures invisible to resolver round trips: moving a
fixed named holiday, and confusing a month offset with a day-of-month numeral.
"""
import random
import re

from training.data.tr_templates import day_in_month, holiday
from training.model.model import renumber


# Independent, literal language labels rather than the generator's inflector.
ORDINALS = (
    "birinci", "ikinci", "üçüncü", "dördüncü", "beşinci", "altıncı",
    "yedinci", "sekizinci", "dokuzuncu", "onuncu", "on birinci",
    "on ikinci", "on üçüncü", "on dördüncü", "on beşinci",
    "on altıncı", "on yedinci", "on sekizinci", "on dokuzuncu",
    "yirminci", "yirmi birinci", "yirmi ikinci", "yirmi üçüncü",
    "yirmi dördüncü", "yirmi beşinci", "yirmi altıncı",
    "yirmi yedinci", "yirmi sekizinci",
)


def test_named_holidays_keep_their_fixed_dates_during_augmentation():
    saw_bare = saw_year = False
    for seed in range(200):
        question, code, _ = holiday(random.Random(seed))
        saw_bare |= code.startswith("*-")
        saw_year |= not code.startswith("*-")
        for aug_seed in range(10):
            q2, code2 = renumber(question, code, random.Random(aug_seed))
            assert (q2, code2) == (question, code)
    assert saw_bare and saw_year


def test_month_offset_and_ordinal_day_survive_numeric_augmentation():
    saw_digits = saw_words = False
    for seed in range(300):
        question, code, _ = day_in_month(random.Random(seed))
        for aug_seed in range(12):
            q2, code2 = renumber(question, code, random.Random(aug_seed))
            # Match the complete period phrase; the weekday/calendar runtime
            # does not participate in this independent language-role check.
            match = re.fullmatch(
                r"(?P<month>(?:\d+|iki) ay önceki ayın|geçen ayın|bu ayın|gelecek ayın) "
                r"(?P<day>.+) gününde", q2
            )
            assert match, q2
            month_text, day_text = match["month"], match["day"]
            offset = {"geçen ayın": -1, "bu ayın": 0, "gelecek ayın": 1,
                      "iki ay önceki ayın": -2}.get(month_text)
            if offset is None:
                offset = -int(month_text.split()[0])
            if day_text.endswith("."):
                saw_digits = True
                day = int(day_text[:-1])
            else:
                saw_words = True
                day = ORDINALS.index(day_text) + 1
            assert code2 == f"month {offset} day {day}", (q2, code2)
    assert saw_digits and saw_words


def test_ordinary_explicit_dates_still_receive_numeric_augmentation():
    question, code = "23 nisan 2024 tarihinde", "2024-04-23"
    changed = False
    for seed in range(30):
        q2, code2 = renumber(question, code, random.Random(seed))
        match = re.fullmatch(r"(\d+) nisan (\d{4}) tarihinde", q2)
        assert match, q2
        assert code2 == f"{int(match[2]):04d}-04-{int(match[1]):02d}"
        changed |= code2 != code
    assert changed
