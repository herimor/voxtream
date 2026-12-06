"""
Russian numerals in the form a sentence asks for; `numbers.py` chooses the form.

    cardinal(21000)              "двадцать одна тысяча"
    cardinal(10000, "gen")       "десяти тысяч"           (более 10000 гектаров)
    cardinal(2, gender="f")      "две"
    ordinal(2017, "prep")        "две тысячи семнадцатом"  (в 2017 году)
    ordinal(5, "gen", "n")       "пятого"                  (5 мая)
    ordinal(2000)                "двухтысячный"
    compound(25)                 "двадцатипяти"            (25-летний)
    counted(5, PERCENT, "gen")   "процентов"

The cases are "nom", "gen", "dat", "acc", "ins" and "prep"; the genders "m", "f", "n"
and, for an ordinal, "pl". The accusative is that of a thing, not of a person ("два",
not "двух"). A thousand is "тысяча", as it is said, not "одна тысяча".
"""

from typing import Dict, List, Tuple

CASES = ("nom", "gen", "dat", "acc", "ins", "prep")
Forms = Dict[str, str]
# a counted noun: its singular and its plural
Noun = Tuple[Forms, Forms]
MAX = 10**15 - 1


def _cases(*forms: str) -> Forms:
    return dict(zip(CASES, forms))


def _soft(stem: str) -> Forms:
    """ "пять": "пяти", "пятью"."""
    return _cases(
        stem + "ь", stem + "и", stem + "и", stem + "ь", stem + "ью", stem + "и"
    )


_ONE = {
    "m": _cases("один", "одного", "одному", "один", "одним", "одном"),
    "f": _cases("одна", "одной", "одной", "одну", "одной", "одной"),
    "n": _cases("одно", "одного", "одному", "одно", "одним", "одном"),
}
_TWO = {
    "m": _cases("два", "двух", "двум", "два", "двумя", "двух"),
    "f": _cases("две", "двух", "двум", "две", "двумя", "двух"),
}
_TEENS = (
    "одиннадцат двенадцат тринадцат четырнадцат пятнадцат шестнадцат семнадцат "
    "восемнадцат девятнадцат"
).split()
_UNITS: Dict[int, Forms] = {
    0: _cases("ноль", "ноля", "нолю", "ноль", "нолём", "ноле"),
    3: _cases("три", "трёх", "трём", "три", "тремя", "трёх"),
    4: _cases("четыре", "четырёх", "четырём", "четыре", "четырьмя", "четырёх"),
    5: _soft("пят"),
    6: _soft("шест"),
    7: _soft("сем"),
    8: _cases("восемь", "восьми", "восьми", "восемь", "восемью", "восьми"),
    9: _soft("девят"),
    10: _soft("десят"),
    **{11 + k: _soft(stem) for k, stem in enumerate(_TEENS)},
}
_TENS: Dict[int, Forms] = {
    20: _soft("двадцат"),
    30: _soft("тридцат"),
    40: _cases("сорок", *["сорока"] * 2, "сорок", *["сорока"] * 2),
    90: _cases("девяносто", *["девяноста"] * 2, "девяносто", *["девяноста"] * 2),
}
_HUNDREDS: Dict[int, Forms] = {
    100: _cases("сто", "ста", "ста", "сто", "ста", "ста"),
    200: _cases("двести", "двухсот", "двумстам", "двести", "двумястами", "двухстах"),
    300: _cases("триста", "трёхсот", "трёмстам", "триста", "тремястами", "трёхстах"),
    400: _cases(
        "четыреста",
        "четырёхсот",
        "четырёмстам",
        "четыреста",
        "четырьмястами",
        "четырёхстах",
    ),
}
for _unit in range(5, 10):
    _f = _UNITS[_unit]
    # "пятьдесят", "пятидесяти", "пятьюдесятью"
    if _unit < 9:
        _TENS[_unit * 10] = _cases(
            _f["nom"] + "десят",
            _f["gen"] + "десяти",
            _f["gen"] + "десяти",
            _f["nom"] + "десят",
            _f["ins"] + "десятью",
            _f["gen"] + "десяти",
        )
    # "пятьсот", "пятисот", "пятистам", "пятьюстами", "пятистах"
    _HUNDREDS[_unit * 100] = _cases(
        _f["nom"] + "сот",
        _f["gen"] + "сот",
        _f["gen"] + "стам",
        _f["nom"] + "сот",
        _f["ins"] + "стами",
        _f["gen"] + "стах",
    )


def masculine(stem: str) -> Noun:
    """A counted noun like "миллион", "процент"."""
    return (
        _cases(stem, stem + "а", stem + "у", stem, stem + "ом", stem + "е"),
        _cases(
            stem + "ы", stem + "ов", stem + "ам", stem + "ы", stem + "ами", stem + "ах"
        ),
    )


THOUSAND: Noun = (
    _cases("тысяча", "тысячи", "тысяче", "тысячу", "тысячей", "тысяче"),
    _cases("тысячи", "тысяч", "тысячам", "тысячи", "тысячами", "тысячах"),
)
PERCENT = masculine("процент")
# the thousands, the millions ...: the noun and its gender
_GROUPS: List[Tuple[Noun, str]] = [
    (THOUSAND, "f"),
    (masculine("миллион"), "m"),
    (masculine("миллиард"), "m"),
    (masculine("триллион"), "m"),
]

_ORDINALS: Dict[int, str] = {
    0: "нулевой",
    1: "первый",
    2: "второй",
    3: "третий",
    4: "четвёртый",
    5: "пятый",
    6: "шестой",
    7: "седьмой",
    8: "восьмой",
    9: "девятый",
    10: "десятый",
    **{11 + k: stem + "ый" for k, stem in enumerate(_TEENS)},
    20: "двадцатый",
    30: "тридцатый",
    40: "сороковой",
    90: "девяностый",
    100: "сотый",
    200: "двухсотый",
    300: "трёхсотый",
    400: "четырёхсотый",
}
for _unit in range(5, 10):
    if _unit < 9:
        _ORDINALS[_unit * 10] = _UNITS[_unit]["gen"] + "десятый"
    _ORDINALS[_unit * 100] = _UNITS[_unit]["gen"] + "сотый"
_GROUP_ORDINALS = ["тысячный", "миллионный", "миллиардный", "триллионный"]
_THIRD = {
    "m": _cases("третий", "третьего", "третьему", "третий", "третьим", "третьем"),
    "f": _cases("третья", "третьей", "третьей", "третью", "третьей", "третьей"),
    "n": _cases("третье", "третьего", "третьему", "третье", "третьим", "третьем"),
    "pl": _cases("третьи", "третьих", "третьим", "третьи", "третьими", "третьих"),
}
# the endings of "пятый" and "второй"; none for the form that is the word itself
_ENDINGS = {
    "m": _cases("", "ого", "ому", "", "ым", "ом"),
    "f": _cases("ая", "ой", "ой", "ую", "ой", "ой"),
    "n": _cases("ое", "ого", "ому", "ое", "ым", "ом"),
    "pl": _cases("ые", "ых", "ым", "ые", "ыми", "ых"),
}


def is_one(n: int) -> bool:
    """True for a number its noun follows in the singular: 1, 21, 101, not 11."""
    return abs(n) % 10 == 1 and abs(n) % 100 != 11


def is_few(n: int) -> bool:
    """True for a number its noun follows in the genitive singular: 2 to 4, 22."""
    return 2 <= abs(n) % 10 <= 4 and not 12 <= abs(n) % 100 <= 14


def counted(n: int, noun: Noun, case: str = "nom") -> str:
    """The form of a noun after the number `n` in `case`: 1 процент, 5 процентов."""
    singular, plural = noun
    if case in ("nom", "acc"):
        if is_one(n):
            return singular[case]
        return singular["gen"] if is_few(n) else plural["gen"]
    return (singular if is_one(n) else plural)[case]


def _below_thousand(n: int, case: str, gender: str) -> List[str]:
    words = []
    if n >= 100:
        words.append(_HUNDREDS[n // 100 * 100][case])
        n %= 100
    if n >= 20:
        words.append(_TENS[n // 10 * 10][case])
        n %= 10
    if n == 1:
        words.append(_ONE[gender][case])
    elif n == 2:
        words.append(_TWO["f" if gender == "f" else "m"][case])
    elif n:
        words.append(_UNITS[n][case])
    return words


def _split(n: int) -> List[int]:
    """The groups of three digits of `n`, the lowest first."""
    groups = []
    while n:
        n, rest = divmod(n, 1000)
        groups.append(rest)
    return groups


def _group(value: int, index: int, case: str) -> List[str]:
    """A group above the first with its noun: "две тысячи", "пяти миллионов"."""
    noun, gender = _GROUPS[index - 1]
    words = [] if value == 1 and index == 1 else _below_thousand(value, case, gender)
    return [*words, counted(value, noun, case)]


def cardinal(n: int, case: str = "nom", gender: str = "m") -> str:
    """`n`, from 0 to 10^15 - 1, in words, in `case`; `gender` for its last 1 or 2."""
    if n == 0:
        return _UNITS[0][case]
    groups = _split(n)
    words: List[str] = []
    for index in range(len(groups) - 1, 0, -1):
        if groups[index]:
            words.extend(_group(groups[index], index, case))
    words.extend(_below_thousand(groups[0], case, gender))
    return " ".join(words)


def decline(lemma: str, case: str = "nom", gender: str = "m") -> str:
    """An ordinal given as "пятый", "второй" or "третий" in another form."""
    if lemma == "третий":
        return _THIRD[gender][case]
    ending = _ENDINGS[gender][case]
    return lemma[:-2] + ending if ending else lemma


def compound(n: int) -> str:
    """
    A number below a thousand as the first part of a word: "двух" (2-этажный),
    "двадцатипяти" (25-летний), "сто" (100-летие), "одно" (1-комнатная).
    """
    parts = []
    hundreds, rest = n // 100 * 100, n % 100
    if hundreds:
        parts.append("сто" if hundreds == 100 else _HUNDREDS[hundreds]["gen"])
    if rest >= 20:
        tens = rest // 10 * 10
        parts.append("девяносто" if tens == 90 else _TENS[tens]["gen"])
        rest %= 10
    if rest == 1:
        parts.append("одно")
    elif rest == 2:
        parts.append(_TWO["m"]["gen"])
    elif rest:
        parts.append(_UNITS[rest]["gen"])
    return "".join(parts)


def ordinal(n: int, case: str = "nom", gender: str = "m") -> str:
    """
    `n` as an ordinal: its last word is the ordinal and takes the case and the gender,
    the words before it stay as they are ("две тысячи семнадцатого"). A round number of
    thousands is one word ("двухтысячный", "тысячный", "десятитысячный").
    """
    if n == 0:
        return decline(_ORDINALS[0], case, gender)
    groups = _split(n)
    lowest = next(index for index, value in enumerate(groups) if value)
    words: List[str] = []
    for index in range(len(groups) - 1, lowest, -1):
        if groups[index]:
            words.extend(_group(groups[index], index, "nom"))
    value = groups[lowest]
    if lowest:
        prefix = "" if value == 1 else compound(value)
        last = prefix + _GROUP_ORDINALS[lowest - 1]
    else:
        if value % 100 == 0:
            tail = value
        elif value % 100 < 20 or value % 10 == 0:
            tail = value % 100
        else:
            tail = value % 10
        words.extend(_below_thousand(value - tail, "nom", "m"))
        last = _ORDINALS[tail]
    words.append(decline(last, case, gender))
    return " ".join(words)
