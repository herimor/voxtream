import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.text.ru import runorm


def test_spoken_value_reads_cardinals_and_ordinals_in_any_case():
    cases = {
        "сто тридцать девять": 139,
        "сто тридцать девятый": 139,
        "ста": 100,
        "восемнадцатое": 18,
        "одна": 1,
        "двух тысяч двадцать третьего": 2023,
        "одной тысячи шестисот": 1600,
        "тысяча шестьсот": 1600,
        "сорока восьми": 48,
        "пятисот двенадцати": 512,
        "семьюстами": 700,
        "нулевой": 0,
        "трёх миллионов": 3_000_000,
    }
    assert {words: runorm.spoken_value(words) for words in cases} == cases
    for words in ("пять процентов", "икс", "", "полтора", "стоит", "семья"):
        assert runorm.spoken_value(words) is None


class FakeNormalizer:
    """`norm` answers every slot of the prompt the way `guard_numbers` sees it."""

    def __init__(self, prompt, prediction):
        self.prompt, self.prediction = prompt, prediction

    def construct_answer(self, prompt, prediction):
        raise AssertionError("replaced by the guard")

    def norm(self, text):
        return self.construct_answer(self.prompt, self.prediction)


def test_the_guard_keeps_the_value_of_a_number():
    normalizer = FakeNormalizer(
        "Поделим на [четыре]<extra_id_0>, это икс минус [двадцать один]<extra_id_1> "
        "и [сто]<extra_id_2> видосов, [т.е.]<extra_id_3> всё.",
        "<extra_id_0> двадцать один<extra_id_1> двадцать первого<extra_id_2> ста"
        "<extra_id_3> то есть</s>",
    )
    runorm.guard_numbers(normalizer)

    text, ok, restored = runorm.normalize(normalizer, "any")

    # the number of another slot is refused, an inflection and an abbreviation pass
    assert text == (
        "Поделим на четыре, это икс минус двадцать первого и ста видосов, то есть всё."
    )
    assert ok and restored == 1


def test_a_slot_without_an_answer_keeps_its_reading():
    normalizer = FakeNormalizer("Ответ [восемь]<extra_id_0>.", "</s>")
    runorm.guard_numbers(normalizer)
    assert runorm.normalize(normalizer, "any") == ("Ответ восемь.", True, 0)


def test_a_text_the_normalizer_fails_on_stays():
    class Broken:
        def norm(self, text):
            raise IndexError("no tags")

    class Empty:
        def norm(self, text):
            return "  "

    assert runorm.normalize(Broken(), "8 цветов") == ("8 цветов", False, 0)
    assert runorm.normalize(Empty(), "8 цветов") == ("8 цветов", False, 0)


def test_a_protocol_is_normalized_once_it_has_the_source_text(tmp_path):
    path = tmp_path / "protocol.parquet"
    pq.write_table(pa.table({"path": ["a"], "text": ["8 цветов"]}), path)
    assert not runorm.is_normalized(path)
    pq.write_table(
        pa.table({"path": ["a"], "source_text": ["8"], "text": ["восемь"]}), path
    )
    assert runorm.is_normalized(path)
    runorm.normalize_protocol(path, gpu=0, procs=1)  # nothing to do, no model
    assert pq.read_table(path).column("text").to_pylist() == ["восемь"]
