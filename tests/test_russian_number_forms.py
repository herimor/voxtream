"""The forms of Russian numerals (`ru/number_forms.py`)."""

import pytest

from voxtream.utils.text.ru.number_forms import (
    PERCENT,
    THOUSAND,
    cardinal,
    compound,
    counted,
    ordinal,
)


@pytest.mark.parametrize(
    "number, words",
    [
        (0, "ноль"),
        (1, "один"),
        (14, "четырнадцать"),
        (21, "двадцать один"),
        (101, "сто один"),
        (1000, "тысяча"),
        (1001, "тысяча один"),
        (2000, "две тысячи"),
        (5000, "пять тысяч"),
        (11000, "одиннадцать тысяч"),
        (21000, "двадцать одна тысяча"),
        (2023, "две тысячи двадцать три"),
        (1_000_000, "один миллион"),
        (2_500_000, "два миллиона пятьсот тысяч"),
        (5_000_000_000, "пять миллиардов"),
    ],
)
def test_a_cardinal_in_the_nominative(number, words):
    assert cardinal(number) == words


@pytest.mark.parametrize(
    "number, genitive, dative, instrumental, prepositional",
    [
        (1, "одного", "одному", "одним", "одном"),
        (2, "двух", "двум", "двумя", "двух"),
        (3, "трёх", "трём", "тремя", "трёх"),
        (4, "четырёх", "четырём", "четырьмя", "четырёх"),
        (8, "восьми", "восьми", "восемью", "восьми"),
        (40, "сорока", "сорока", "сорока", "сорока"),
        (58, "пятидесяти восьми", "пятидесяти восьми", "пятьюдесятью восемью",
         "пятидесяти восьми"),
        (90, "девяноста", "девяноста", "девяноста", "девяноста"),
        (100, "ста", "ста", "ста", "ста"),
        (200, "двухсот", "двумстам", "двумястами", "двухстах"),
        (348, "трёхсот сорока восьми", "трёмстам сорока восьми",
         "тремястами сорока восемью", "трёхстах сорока восьми"),
        (800, "восьмисот", "восьмистам", "восемьюстами", "восьмистах"),
        (1000, "тысячи", "тысяче", "тысячей", "тысяче"),
        (2000, "двух тысяч", "двум тысячам", "двумя тысячами", "двух тысячах"),
        (21000, "двадцати одной тысячи", "двадцати одной тысяче",
         "двадцатью одной тысячей", "двадцати одной тысяче"),
        (5_000_000, "пяти миллионов", "пяти миллионам", "пятью миллионами",
         "пяти миллионах"),
    ],
)  # fmt: skip
def test_a_cardinal_in_the_other_cases(
    number, genitive, dative, instrumental, prepositional
):
    assert cardinal(number, "gen") == genitive
    assert cardinal(number, "dat") == dative
    assert cardinal(number, "ins") == instrumental
    assert cardinal(number, "prep") == prepositional


def test_the_gender_is_that_of_the_last_one_or_two():
    assert cardinal(2, gender="f") == "две" and cardinal(22, gender="f").endswith("две")
    assert cardinal(1, gender="n") == "одно" and cardinal(1, "acc", "f") == "одну"
    assert cardinal(21, "gen", "f") == "двадцати одной"
    # the thousands are feminine whatever is counted
    assert cardinal(2001, gender="n") == "две тысячи одно"


@pytest.mark.parametrize(
    "number, words",
    [
        (0, "нулевой"),
        (1, "первый"),
        (3, "третий"),
        (4, "четвёртый"),
        (13, "тринадцатый"),
        (40, "сороковой"),
        (50, "пятидесятый"),
        (90, "девяностый"),
        (100, "сотый"),
        (101, "сто первый"),
        (120, "сто двадцатый"),
        (300, "трёхсотый"),
        (1000, "тысячный"),
        (1900, "тысяча девятисотый"),
        (1941, "тысяча девятьсот сорок первый"),
        (1990, "тысяча девятьсот девяностый"),
        (2000, "двухтысячный"),
        (2017, "две тысячи семнадцатый"),
        (10000, "десятитысячный"),
        (2_000_000, "двухмиллионный"),
    ],
)
def test_an_ordinal_is_its_last_word(number, words):
    assert ordinal(number) == words


def test_an_ordinal_takes_the_case_and_the_gender():
    assert ordinal(2017, "prep") == "две тысячи семнадцатом"
    assert ordinal(2017, "gen") == "две тысячи семнадцатого"
    assert ordinal(2020, "dat") == "две тысячи двадцатому"
    assert ordinal(2, "ins") == "вторым" and ordinal(2, "nom", "f") == "вторая"
    assert ordinal(5, "gen", "n") == "пятого" and ordinal(5, "nom", "n") == "пятое"
    assert ordinal(5, "acc", "f") == "пятую" and ordinal(15, "prep", "f") == (
        "пятнадцатой"
    )
    assert ordinal(90, "gen", "pl") == "девяностых"
    assert [ordinal(3, case, "m") for case in ("nom", "gen", "dat", "ins", "prep")] == [
        "третий",
        "третьего",
        "третьему",
        "третьим",
        "третьем",
    ]
    assert ordinal(3, "nom", "f") == "третья" and ordinal(3, "nom", "n") == "третье"
    assert ordinal(23, "gen", "f") == "двадцать третьей"


def test_a_number_as_the_first_part_of_a_word():
    numbers = (1, 2, 3, 5, 11, 21, 25, 40, 90, 100, 150, 300)
    assert [compound(n) for n in numbers] == [
        "одно",
        "двух",
        "трёх",
        "пяти",
        "одиннадцати",
        "двадцатиодно",
        "двадцатипяти",
        "сорока",
        "девяносто",
        "сто",
        "стопятидесяти",
        "трёхсот",
    ]


def test_a_counted_noun_follows_its_number():
    assert [counted(n, PERCENT) for n in (1, 2, 5, 11, 21, 22)] == [
        "процент",
        "процента",
        "процентов",
        "процентов",
        "процент",
        "процента",
    ]
    assert counted(1, PERCENT, "gen") == "процента"
    assert counted(5, PERCENT, "gen") == "процентов"
    assert counted(5, PERCENT, "dat") == "процентам"
    assert counted(21, THOUSAND, "ins") == "тысячей"
    assert counted(1, THOUSAND, "acc") == "тысячу"
