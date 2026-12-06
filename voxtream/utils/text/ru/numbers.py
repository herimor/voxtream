"""
Russian numbers in words, for `normalize_text`.

    spell_numbers("В 2017 году уничтожили более 10000 гектаров.")
    -> "В две тысячи семнадцатом году уничтожили более десяти тысяч гектаров."

A number in digits says nothing of its form; the words around it do. The form is chosen
by rules that look at the word before the number and the word after it, and a number
they say nothing of is the cardinal in the nominative. The forms themselves are those
of `number_forms.py`. Written in words, a number takes its stress from the
stress model like any other word.

An ordinal:

- a year: "2017 год", "в 2017 году", "до 2017 года", "к 2017 году", "в 1941 1945
  годах" (a range comes without its dash), "в 2017 г.", "с 2010 по 2015 год"; a year
  that stands without the word, after a month or a part of a year ("в мае 2017",
  "в конце 2017") and after "в" ("в 2017.", "в 2017 он"). The word written short
  after it is written out, in the case of the year (`expand_short`): "в 2017 г." is
  "в две тысячи семнадцатом году", "с 1970-х гг." is "с тысяча девятьсот
  семидесятых годов", "в 1941 1945 гг." ends in "годах";
- a day before its month: "5 мая" ("пятого мая"), "на 5 мая" ("на пятое"), "к 5 мая";
- a number written with its ending: "21-го", "7-му", "5-й", "3-я", "1-е", "в 5-м",
  "90-х" ("девяностых"); "2-х", "5-ти", "2-мя" are cardinals written the same way;
- a number before a singular noun it cannot count. A cardinal takes "1 класс", "2
  класса", "5 классов", so "5 класс", "в 9 классе", "на 3 этаже", "на 15 минуте" and
  "5 места" are ordinals; "до 3 класса" is, because "до трёх" would take "классов".
  This needs the forms of the noun and its gender, and there is no dictionary here:
  the rule knows the nouns listed below, about two hundred. Of those, the ones that
  are numbered more often than counted take an ordinal for "1 класс", "21 век" too.

A cardinal in another case:

- after a word that governs one: the genitive after "более", "до", "от", "из",
  "около", "после" ... ("более десяти тысяч", "от пяти до семи"), the dative after "к"
  ("к пяти часам"), the instrumental after "между", "над", "перед", the prepositional
  after "о", "при";
- before a noun in a plural form of that case, after "в", "на", "по" or "с": "в пяти
  километрах", "с пятью друзьями"; "с" without one is the genitive ("с пяти лет");
- "одна", "две", "одно" before a feminine or a neuter noun of the list ("2 минуты",
  "21 страна", "1 слово"), and the case of that noun for a number that ends in one
  ("около 1 часа": "одного").

Everything else is as it was: an integer ("21000": "двадцать одна тысяча"), a decimal
with a comma or a point ("5,8": "пять и восемь десятых", in the nominative), a per cent
sign after either ("12%": "двенадцать процентов", "более 12%": "более двенадцати
процентов") and a minus in front. Two numbers around a point that can be an hour and
its minutes are read as the two numbers, in the case of their place ("11.00":
"одиннадцать ноль ноль", "после 11.00": "после одиннадцати ноль ноль", which is also
what "11:00" comes to; so is "3.14"). A number that opens with a zero, or one of
more than fifteen digits, is read digit by digit ("007"); an hour before its minutes
is not ("с 06 30": "с шести тридцати"). A number that opens a
compound word is its first part ("25-летний": "двадцатипятилетний"). "г" after a
number that is not a year is the gram, with a full stop or without one ("5 г. соли":
"пять граммов соли", "2,5 г": "два и пять десятых грамма"); a number from 1000 to
2100 before "г." is a year, and before "г" one after "в", a month or a part of a
year is. A number written
into any other word is left to espeak-ng ("5G"), and so is a date ("12.05.2023").

What the rules do not see: the case a verb asks for ("управляет 5 заводами" is read
from the noun, "достиг 5 тысяч" is not), an ordinal before a noun that is not listed
("5 канал"), an adjective between the number and its noun, Roman numerals. Such a
number is the nominative cardinal, as espeak-ng would have read it.
"""

import re
from typing import Dict, FrozenSet, List, Optional, Tuple

from voxtream.utils.text.ru.number_forms import (
    PERCENT,
    cardinal,
    compound,
    counted,
    is_few,
    is_one,
    masculine,
    ordinal,
)

_ONES = "ноль один два три четыре пять шесть семь восемь девять".split()
_FRACTIONS = [
    ("десятая", "десятых", "десятых"),
    ("сотая", "сотых", "сотых"),
    ("тысячная", "тысячных", "тысячных"),
]
MAX_DIGITS = 15

# a number that is a word of its own: not written into one ("5G", "ТУ-154" is taken,
# its number stands alone), and not a part of a date or a version ("1.2.3")
_NUMBER_RE = re.compile(
    r"(?<![\w.,])(?P<minus>-)?(?P<whole>\d+)(?:(?P<mark>[.,])(?P<fraction>\d+))?"
    r"(?P<percent>\s?%)?(?![\w]|-\w|[.,]\d)"
)
# a number with an ending or a word written onto it: "21-го", "90-х", "25-летний"
_SUFFIXED_RE = re.compile(r"(?<![\w.,-])(?P<whole>\d+)-(?P<tail>[а-яё]+)(?![\w-])")
_WORD = r"[^\W\d_]+"
_BEFORE_RE = re.compile(rf"({_WORD})\s+$")
# the numbers of a range before a number: "5 7", "5 и 7" (a dash is a space by now)
_RANGE_BEFORE_RE = re.compile(r"(?:\d+\s+(?:(?:и|или)\s+)?)+$")
_AFTER_RE = re.compile(rf"\s+({_WORD})(\.?)")
_RANGE_AFTER_RE = re.compile(r"(?:\s+(?:(?:и|или|по|до)\s+)?\d+(?![\w]|-\w|[.,]\d))+")
_LINK_RE = re.compile(r"\s(?:по|до)\s")
_FIRST_YEAR_RE = re.compile(r"(?<!\d)(\d{4})\s+$")
# a word written short after a number: the year ("2017 г.", "1970-х гг.") and the
# gram ("5 г", "2,5 г.")
_SHORT_RE = re.compile(
    r"(?<![\w.,-])(?P<number>(?P<whole>\d+)(?:[.,](?P<fraction>\d+))?"
    r"(?:-(?P<tail>[а-яё]+))?)\s*(?P<short>гг?)(?:(?P<dot>\.)(?!\w)|\b)"
)
_MINUTES_RE = re.compile(r"\s[0-5]\d(?!\d)")


def _fold(word: str) -> str:
    return word.lower().replace("ё", "е")


def _words(text: str) -> FrozenSet[str]:
    return frozenset(_fold(word) for word in text.split())


# the words a cardinal follows in the genitive, the dative ...
_GEN_PREV = _words(
    "без для до из изо от ото у около более менее больше меньше свыше порядка после "
    "против вместо кроме среди старше младше выше ниже дороже дешевле дольше позже "
    "раньше позднее ранее тяжелее легче длиннее короче шире глубже быстрее медленнее "
    "дальше ближе моложе толще тоньше сильнее слабее крупнее мельче течение "
    "протяжении возрасте размере количестве объёме районе пределах числе высоте "
    "глубине расстоянии"
)
_WITH = _words("с со")
_DAT_PREV = _words("к ко благодаря согласно вопреки")
_INS_PREV = _words("над надо перед передо между меж")
_PREP_PREV = _words("о об обо при")
_IN = _words("в во")
_ON = _words("в во на по")
# the words a noun follows in the accusative where it could be the nominative
_ACC_PREV = _words("в во на за через про по под")

_MONTH_STEMS = (
    "январ феврал март апрел ма июн июл август сентябр октябр ноябр декабр"
).split()
_MONTHS_GEN = _words(
    "января февраля марта апреля мая июня июля августа сентября октября ноября декабря"
)
_MONTHS = _MONTHS_GEN | _words(
    "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь "
    "январе феврале марте апреле мае июне июле августе сентябре октябре ноябре декабре"
)
# a part of a year, before the year: "в конце 2017", "летом 2017"
_YEAR_PARTS = _words(
    "начала конца середины начале конце середине начало конец середина итогам итоги "
    "весной летом осенью зимой весны лета осени зимы весна лето осень зима"
)
# after "в 2017": the words that are not what the number counts
_NOT_COUNTED = _words(
    "он она оно они мы я ты вы это этот эта эти был была было были будет и а но или "
    "на в во с со по к ко у из за от до не же уже ещё когда как что где"
)
_YEAR_FORMS = {
    "год": "nom",
    "года": "gen",
    "году": "prep",
    "годом": "ins",
    "годе": "prep",
    "годы": "nom",
    "годов": "gen",
    "годах": "prep",
    "годам": "dat",
    "годами": "ins",
}
_YEARS_PLURAL = _words("годы годов годах годам годами")
_YEAR_ABBREVIATIONS = _words("г гг")
# "год" in a case, one year and several; "в 2017 году" and "о 2017 годе" are told
# apart where the word is written
_YEAR_WORDS = {
    "nom": ("год", "годы"),
    "gen": ("года", "годов"),
    "dat": ("году", "годам"),
    "acc": ("год", "годы"),
    "ins": ("годом", "годами"),
    "prep": ("году", "годах"),
}
GRAM = masculine("грамм")
# the words after which a day is named, not the time something happened at
_DAY_NAMED = _words(
    "сегодня завтра вчера послезавтра позавчера было будет наступило наступает это"
)

# ---------------------------------------------------------------------------
# The nouns the rules know: every singular form, with the gender of the noun, the
# cases the form can be and how the noun is used with a number
# ---------------------------------------------------------------------------

COUNTED, NUMBERED, DATED = 0, 1, 2
Entry = Tuple[str, FrozenSet[str], int]
_NOUNS: Dict[str, Entry] = {}
_CASES = ("nom", "gen", "dat", "acc", "ins", "prep")


def _add(gender: str, use: int, forms: List[str]) -> None:
    cases: Dict[str, set] = {}
    for case, form in zip(_CASES, forms):
        cases.setdefault(_fold(form), set()).add(case)
    for form, names in cases.items():
        _NOUNS.setdefault(form, (gender, frozenset(names), use))


def _masculine(text: str, use: int) -> None:
    for word in text.split():
        _add("m", use, [word, word + "а", word + "у", word, word + "ом", word + "е"])


def _feminine(text: str, use: int) -> None:
    for word in text.split():
        stem = word[:-1]
        if word.endswith("ь"):
            forms = [word, stem + "и", stem + "и", word, word + "ю", stem + "и"]
        elif word.endswith("ия"):
            forms = [word, stem + "и", stem + "и", stem + "ю", stem + "ей", stem + "и"]
        elif word.endswith("ья"):
            forms = [word, stem + "и", stem + "е", stem + "ю", stem + "ёй", stem + "е"]
        elif word.endswith("я"):
            forms = [word, stem + "и", stem + "е", stem + "ю", stem + "ей", stem + "е"]
        else:
            genitive = stem + ("и" if stem[-1] in "гкхжчшщ" else "ы")
            instrumental = stem + ("ей" if stem[-1] in "цжчшщ" else "ой")
            forms = [word, genitive, stem + "е", stem + "у", instrumental, stem + "е"]
        _add("f", use, forms)


def _neuter(text: str, use: int) -> None:
    for word in text.split():
        stem = word[:-1]
        if word.endswith("о"):
            forms = [word, stem + "а", stem + "у", word, stem + "ом", stem + "е"]
        elif word.endswith("ие"):
            forms = [word, stem + "я", stem + "ю", word, word + "м", stem + "и"]
        else:
            forms = [word, stem + "я", stem + "ю", word, word + "м", word]
        _add("n", use, forms)


# a noun whose genitive plural is its nominative singular ("5 раз", "5 человек") is
# not here: the rule would read its plural as a singular
_add("n", DATED, ["число", "числа", "числу", "число", "числом", "числе"])
_add("m", COUNTED, ["день", "дня", "дню", "день", "днём", "дне"])
_add("m", COUNTED, ["месяц", "месяца", "месяцу", "месяц", "месяцем", "месяце"])
_add("m", NUMBERED, ["уровень", "уровня", "уровню", "уровень", "уровнем", "уровне"])
_add("m", NUMBERED, ["абзац", "абзаца", "абзацу", "абзац", "абзацем", "абзаце"])
_masculine("час", COUNTED)
_masculine(
    "класс век том тур курс раунд сезон канал номер квартал эпизод пункт параграф "
    "раздел съезд этап семестр триместр разряд сорт тайм период выпуск созыв ранг "
    "дивизион микрорайон подъезд корпус батальон отряд взвод полк акт блок сектор "
    "вагон маршрут округ этаж ряд круг урок слайд сет гейм вопрос шаг",
    NUMBERED,
)
_feminine(
    "минута секунда неделя страна сторона книга школа команда женщина девушка "
    "девочка машина комната квартира улица игра работа задача проблема причина "
    "единица тонна штука копейка точка буква цифра ошибка картина победа война "
    "волна пара половина сотня дюжина миля песня станция партия семья монета "
    "звезда планета функция операция реакция комиссия экспедиция остановка тысяча "
    "треть четверть область площадь скорость модель цель роль медаль дверь запись "
    "новость возможность особенность должность попытка",
    COUNTED,
)
_feminine(
    "глава страница строка строчка серия статья стадия позиция версия категория "
    "поправка дивизия армия бригада рота симфония линия группа секция смена лига "
    "редакция часть степень ступень очередь",
    NUMBERED,
)
_neuter(
    "слово дело окно письмо кольцо яйцо озеро дерево правило государство общество "
    "устройство средство чувство кресло очко поле море здание решение предложение "
    "условие событие значение направление произведение сообщение мнение открытие",
    COUNTED,
)
_neuter(
    "место лицо поколение тысячелетие столетие десятилетие издание действие "
    "отделение задание упражнение измерение занятие заседание",
    NUMBERED,
)


def form(n: int, forms: Tuple[str, str, str]) -> str:
    """The form of a counted word after the number `n`: 1 год, 2 года, 5 лет."""
    if is_one(n):
        return forms[0]
    return forms[1] if is_few(n) else forms[2]


def digits(text: str) -> str:
    """A run of digits read one at a time."""
    return " ".join(_ONES[int(d)] for d in text)


def is_number(text: str) -> bool:
    """True for a run of digits that is read as a number, not digit by digit."""
    return len(text) <= MAX_DIGITS and not (len(text) > 1 and text[0] == "0")


def integer(text: str) -> str:
    """A run of digits as a number, or digit by digit where it is not one."""
    return cardinal(int(text)) if is_number(text) else digits(text)


# ---------------------------------------------------------------------------
# The words around a number
# ---------------------------------------------------------------------------


def _before(text: str, start: int) -> str:
    """The word a number stands after, or the first number of its range does."""
    head = text[:start]
    chain = _RANGE_BEFORE_RE.search(head)
    if chain:
        head = head[: chain.start()]
    found = _BEFORE_RE.search(head)
    return _fold(found[1]) if found else ""


def _after(text: str, end: int) -> Tuple[str, bool, bool]:
    """
    The word after a number, whether a full stop closes it ("г.") and whether it was
    reached over a "по" or a "до": in "с 5 по 7 класс" the noun of the 5 is that of
    the 7, and its case is not.
    """
    rest = text[end:]
    linked = False
    chain = _RANGE_AFTER_RE.match(rest)
    if chain:
        linked = bool(_LINK_RE.search(chain[0]))
        rest = rest[chain.end() :]
    found = _AFTER_RE.match(rest)
    if not found:
        return "", False, linked
    return _fold(found[1]), bool(found[2]), linked


def _governed(prev: str) -> Optional[str]:
    """The case the word before a number asks of it, if it asks for one."""
    if prev in _GEN_PREV or prev in _WITH:
        return "gen"
    if prev in _DAT_PREV:
        return "dat"
    if prev in _INS_PREV:
        return "ins"
    if prev in _PREP_PREV:
        return "prep"
    return None


def _instrumental_plural(word: str, noun: bool = False) -> bool:
    endings = ("ами", "ями") if noun else ("ами", "ями", "ьми", "ыми", "ими")
    return len(word) > 5 and word.endswith(endings)


def _cardinal_case(prev: str, nxt: str, n: int = 0) -> str:
    """The case of the cardinal `n` between the two words."""
    if prev in _WITH:
        # "с пятью друзьями", and "с пяти лет", "с пяти до семи"
        return "ins" if _instrumental_plural(nxt) else "gen"
    case = _governed(prev)
    if case:
        return case
    if prev in _ON and len(nxt) > 4 and nxt.endswith(("ах", "ях")):
        return "prep"
    # no word asks for it: "управляет 5 заводами", and not "Маккордом 1998 новыми"
    if _instrumental_plural(nxt, noun=True) and not 1900 <= n <= 2099:
        if nxt not in ("цунами", "оригами", "салями"):
            return "ins"
    return "nom"


def _year_case(
    n: int, prev: str, nxt: str, dot: bool, linked: bool, short: bool = False
) -> Optional[str]:
    """
    The case of `n` read as the ordinal of a year; None if it is not a year. `short`
    is for the second year of a range, written with two digits after the first
    ("в 1995 96 годах").
    """
    abbreviated = nxt in _YEAR_ABBREVIATIONS and dot and (1000 <= n <= 2100 or short)
    if nxt in _YEAR_FORMS or abbreviated:
        if (
            n < 1000
            and not short
            and (
                nxt in _YEARS_PLURAL
                or (nxt == "год" and is_one(n))
                or (nxt == "года" and (is_few(n) or (is_one(n) and _governed(prev))))
            )
        ):
            # "21 год", "3 года", "около 1 года": years that are counted
            return None
        if abbreviated or linked:
            # "в 2017 г.", "с 2010 по 2015 год": the word before says the case
            if prev in _IN and abbreviated:
                return "prep"
            if prev in _MONTHS or prev in _YEAR_PARTS:
                return "gen"
            return _governed(prev) or ("nom" if abbreviated else _YEAR_FORMS[nxt])
        if nxt == "году":
            return "dat" if prev in _DAT_PREV else "prep"
        return _YEAR_FORMS[nxt]
    if not 1000 <= n <= 2100:
        return None
    if prev in _MONTHS or prev in _YEAR_PARTS:
        # "в мае 2017", "в конце 2017"
        return "gen"
    if 1900 <= n <= 2099 and (not nxt or (prev in _IN and nxt in _NOT_COUNTED)):
        if prev in _IN:
            return "prep"
        if prev in _WITH or prev in ("до", "после", "от"):
            return "gen"
        if prev in ("к", "ко"):
            return "dat"
        if prev == "по":
            return "nom"
    return None


def _day_case(prev: str) -> str:
    """The case of a day before its month: "пятого мая" unless a word says another."""
    if prev in _DAT_PREV:
        return "dat"
    if prev in _INS_PREV:
        return "ins"
    if prev in ("на", "по", "за", "в", "во") or prev in _DAY_NAMED:
        return "nom"
    return "gen"


def _noun_case(cases: FrozenSet[str], prev: str) -> str:
    """The case of a noun form where it stands, of those it can be."""
    if cases == {"dat"} and prev in ("в", "во", "на"):
        return "prep"  # "в пятом часу", "в первом ряду"
    if "nom" in cases:
        return "acc" if "acc" in cases and prev in _ACC_PREV else "nom"
    governed = _governed(prev)
    if governed in cases:
        return governed
    for case in ("prep", "gen", "dat", "acc", "ins"):
        if case in cases:
            return case
    return "nom"


def _before_noun(n: int, prev: str, nxt: str, linked: bool) -> Optional[str]:
    """`n` before a noun the rules know, None before any other word."""
    entry = _NOUNS.get(nxt)
    if entry is None:
        return None
    gender, cases, use = entry
    case = _noun_case(cases, prev)
    if is_one(n):
        # "1 час" is one hour and "1 класс" the first; "на 21 минуте" is the minute
        numbered = use != COUNTED or (case == "prep" and prev in ("на", "в", "во"))
    elif is_few(n) and "gen" in cases:
        # "2 класса" is two of them; "до 2 класса" is the second ("до двух классов")
        numbered = use == DATED or _governed(prev) == "gen"
    else:
        numbered = True
    if numbered:
        if linked:
            case = _governed(prev) or case
        return ordinal(n, case, gender)
    if is_one(n):
        return cardinal(n, case, gender)
    return cardinal(n, _cardinal_case(prev, nxt, n), gender)


def _read(
    n: int, prev: str, nxt: str, dot: bool, linked: bool, short: bool = False
) -> str:
    """The integer `n` between the words `prev` and `nxt`."""
    year = _year_case(n, prev, nxt, dot, linked, short)
    if year:
        return ordinal(n, year)
    if nxt in _MONTHS_GEN and 1 <= n <= 31:
        return ordinal(n, _day_case(prev), "n")
    return _before_noun(n, prev, nxt, linked) or cardinal(
        n, _cardinal_case(prev, nxt, n)
    )


# ---------------------------------------------------------------------------
# A number with its ending
# ---------------------------------------------------------------------------

# the ending written after a number: an ordinal ("o") in a case and a gender
_TAILS: Dict[str, Tuple[str, str]] = {
    **dict.fromkeys(("го", "ого", "его"), ("gen", "m")),
    **dict.fromkeys(("му", "ому", "ему"), ("dat", "m")),
    **dict.fromkeys(("я", "ая", "ья"), ("nom", "f")),
    **dict.fromkeys(("е", "ое", "ье"), ("nom", "n")),
    **dict.fromkeys(("ю", "ую", "ью"), ("acc", "f")),
    **dict.fromkeys(("ом", "ем"), ("prep", "m")),
    **dict.fromkeys(("ым", "им"), ("ins", "m")),
    # "второй" as it is, "пятой": the feminine is both
    "ой": ("gen", "f"),
    "ые": ("nom", "pl"),
    "ых": ("gen", "pl"),
    "ыми": ("ins", "pl"),
}


def _suffixed(match: "re.Match[str]") -> str:
    whole, tail = match.group("whole"), match.group("tail")
    if not is_number(whole):
        return match[0]
    n = int(whole)
    text = match.string
    prev = _before(text, match.start())
    nxt = _after(text, match.end())[0]
    decade = n >= 10 and n % 10 == 0
    if tail in ("й", "ый", "ий"):
        # "5-й день", and "на 5-й минуте": a feminine noun in another case follows
        if nxt in _NOUNS:
            feminine = _NOUNS[nxt][0] == "f" and "nom" not in _NOUNS[nxt][1]
        else:
            feminine = len(nxt) > 3 and nxt.endswith(("е", "и", "ы", "ой", "ей"))
        return ordinal(n, "gen", "f") if feminine else ordinal(n)
    if tail == "х":
        # "90-х": "девяностых"; "2-х": "двух"
        return ordinal(n, "gen", "pl") if decade else cardinal(n, "gen")
    if tail == "е" and decade and nxt in ("годы", "года", "гг"):
        return ordinal(n, "nom", "pl")
    if tail == "м":
        if n in (2, 3, 4) and prev in _DAT_PREV | {"по"}:
            return cardinal(n, "dat")
        return ordinal(n, "prep" if prev in _PREP_PREV | _ON else "ins")
    if tail in ("ти", "и", "ми"):
        return cardinal(n, "gen")  # "5-ти", "7-ми"
    if tail == "мя":
        return cardinal(n, "ins")
    if tail in _TAILS:
        return ordinal(n, *_TAILS[tail])
    if len(tail) >= 4 and 0 < n <= 1000:
        # "25-летний": the number is the first part of the word
        return ("тысяче" if n == 1000 else compound(n)) + tail
    return match[0]


# ---------------------------------------------------------------------------
# A word written short after a number
# ---------------------------------------------------------------------------


def _ending_case(n: int, tail: str, prev: str, plural: bool) -> Optional[str]:
    """The case of the years after a number with its ending: "1970-х гг."."""
    if plural:
        if tail in ("х", "ых"):
            if not (n >= 10 and n % 10 == 0):
                return None  # "2-х": a cardinal
            # "в семидесятых годах", "с семидесятых годов": the ending is of both
            return "prep" if prev in _IN or prev in _PREP_PREV else "gen"
        if tail in ("е", "ые"):
            return "nom"
        if tail in ("м", "ым"):
            return "ins" if prev in _INS_PREV else "dat"
        return "ins" if tail == "ыми" else None
    if tail in ("й", "ый", "ий"):
        return "nom"
    if tail == "м":
        return "prep" if prev in _PREP_PREV | _ON else "ins"
    case, gender = _TAILS.get(tail, ("", ""))
    return case if gender == "m" else None


def _short_year(match: "re.Match[str]", prev: str) -> Optional[str]:
    """ "год" in the form it has after the number of `match`, None if it is no year."""
    whole, tail = match.group("whole"), match.group("tail")
    if match.group("fraction") or not is_number(whole):
        return None
    n = int(whole)
    plural = match.group("short") == "гг"
    if tail is not None:
        case = _ending_case(n, tail, prev, plural)
    elif plural or match.group("dot"):
        text = match.string
        first = _FIRST_YEAR_RE.search(text[: match.start()])
        short = bool(first) and len(whole) == 2 and 1000 <= int(first[1]) <= 2100
        case = _year_case(n, prev, match.group("short"), True, False, short)
    elif 1000 <= n <= 2100 and (prev in _IN or prev in _MONTHS or prev in _YEAR_PARTS):
        # "в 2017 г": the full stop was left out; "1500 г муки" is a weight
        case = "gen" if prev not in _IN else "prep"
    else:
        return None
    if case is None:
        return None
    if case == "prep" and not plural and prev in _PREP_PREV:
        return "годе"
    return _YEAR_WORDS[case][plural]


def _short_gram(match: "re.Match[str]", prev: str) -> Optional[str]:
    """ "грамм" in the form it has after the number of `match`, None if it is none."""
    if match.group("short") != "г" or match.group("tail") is not None:
        return None
    if _after(match.string, match.end())[0].startswith("класс"):
        return None  # "в 5 г классе": the letter of a class
    if match.group("fraction"):
        return GRAM[0]["gen"]  # "два и пять десятых грамма"
    whole = match.group("whole")
    if not is_number(whole):
        return None
    return counted(int(whole), GRAM, _cardinal_case(prev, ""))


def _short_word(match: "re.Match[str]") -> str:
    text = match.string
    prev = _before(text, match.start())
    word = _short_year(match, prev) or _short_gram(match, prev)
    if word is None:
        return match[0]
    # the full stop of the short word closes a sentence only before a capital letter
    # and at the end of the text
    rest = text[match.end() :].lstrip()
    stop = "." if match.group("dot") and (not rest or rest[0].isupper()) else ""
    return f"{match.group('number')} {word}{stop}"


def expand_short(text: str) -> str:
    """
    `text` with the word written out that stands short after a number: "год" after a
    year ("в 2017 г." is "в 2017 году", "с 1970-х гг." is "с 1970-х годов") and "грамм"
    after any other number ("5 г. соли" is "5 граммов соли"), in the case the number
    is read in. "г." that follows no number is left as it is ("г. Москва").
    """
    if "г" not in text or not any(char.isdigit() for char in text):
        return text
    return _SHORT_RE.sub(_short_word, text)


def _is_time(match: "re.Match[str]") -> bool:
    """True for two numbers around a point that can be an hour and its minutes."""
    whole, fraction = match.group("whole"), match.group("fraction")
    return (
        match.group("mark") == "."
        and not match.group("minus")
        and not match.group("percent")
        and len(fraction) == 2
        and len(whole) <= 2
        and int(whole) < 24
        and int(fraction) < 60
    )


def _is_hour(match: "re.Match[str]") -> bool:
    """True for an hour written with a zero before its minutes: "06 30" is "06:30"."""
    whole = match.group("whole")
    return (
        len(whole) == 2
        and whole[0] == "0"
        and whole != "00"
        and bool(_MINUTES_RE.match(match.string, match.end()))
    )


def _spell(match: "re.Match[str]") -> str:
    whole, fraction = match.group("whole"), match.group("fraction")
    percent = bool(match.group("percent"))
    text = match.string
    if fraction is not None:
        if _is_time(match):
            # "11.00", "7.30": an hour and its minutes, as "11:00" is read
            case = _cardinal_case(_before(text, match.start()), "")
            minutes = int(fraction)
            return f"{cardinal(int(whole), case)} " + (
                cardinal(minutes, case) if minutes >= 10 else digits(fraction)
            )
        words = integer(whole)
        if len(fraction) <= len(_FRACTIONS):
            # "пять и восемь десятых", "три и четырнадцать сотых"
            value = int(fraction)
            words += f" и {cardinal(value, gender='f')} "
            words += form(value, _FRACTIONS[len(fraction) - 1])
        else:
            words += " и " + digits(fraction)
        if percent:
            # a fraction takes the form of 2 to 4: "три и пять десятых процента"
            words += " " + PERCENT[0]["gen"]
    elif not is_number(whole) and not _is_hour(match):
        words = digits(whole)
    else:
        n = int(whole)
        prev = _before(text, match.start())
        if percent:
            case = _cardinal_case(prev, "")
            words = f"{cardinal(n, case)} {counted(n, PERCENT, case)}"
        elif match.group("minus"):
            words = cardinal(n, _cardinal_case(prev, ""))
        else:
            # "1995 96": the second year of a range, after the first
            first = _FIRST_YEAR_RE.search(text[: match.start()])
            short = bool(first) and len(whole) == 2 and 1000 <= int(first[1]) <= 2100
            words = _read(n, prev, *_after(text, match.end()), short)
    if match.group("minus"):
        words = "минус " + words
    return words


def spell_numbers(text: str) -> str:
    """`text` with its numbers in words; a text without digits comes back as it is."""
    if not any(char.isdigit() for char in text):
        return text
    text = expand_short(text)
    return _NUMBER_RE.sub(_spell, _SUFFIXED_RE.sub(_suffixed, text))
