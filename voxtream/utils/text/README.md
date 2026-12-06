# Text normalization and phonemization

English text normalization and phonemization utils adapted from the
[XTTS repository](https://github.com/coqui-ai/TTS): `normalizer.py`, `number_norm.py`,
`time_norm.py`, `phonemizer.py`.

## Other languages

| file | what |
| --- | --- |
| `languages.py` | the languages of the data plan: espeak voice or front end, word aligner |
| `multilingual.py` | `normalize_text(text, lang)`: one punctuation and digit alphabet for every script |
| `ru/numbers.py` | `spell_numbers(text)`: Russian numbers in words, in the form the words around them ask for, for `normalize_text` |
| `ru/number_forms.py` | `cardinal(n, case, gender)`, `ordinal(n, case, gender)`: the forms of Russian numerals |
| `ru/stress.py` | Russian word stress from RUAccent, and the stress written into a text with `+` |
| `ru/runorm.py` | RUNorm over the `text` column of a protocol: Russian transcripts of a dataset in words |
| `g2p.py` | `build_g2p(lang)(text)`: normalized text, words, phonemes per word, punctuation |
| `g2p_frontends.py` | front ends for the languages espeak-ng cannot read |

`normalize_text` does what is the same in every language: it folds each script's
punctuation onto `. , ? !` (plus the apostrophe and the hyphen inside a word), turns the
digits of any script into ASCII digits, drops quotes, brackets, emoji and invisible
characters, and keeps numbers in one piece (`10 000`, `3:30`, `1990-1995`). Russian numbers are then written
in words (`ru/numbers.py`), in the form the words around them ask for: `в 2017
году` is `в две тысячи семнадцатом году`, `5 мая` is `пятого мая`, `более 10000` is
`более десяти тысяч`, `в 9 классе` is `в девятом классе`, `21-го` is `двадцать
первого`, `5,8` is `пять и восемь десятых`, `12%` is `двенадцать процентов`. `г.` and
`гг.` after a year are written out in the case of the year: `в 2017 г.` is `в две
тысячи семнадцатом году`, `с 1970-х гг.` is `с тысяча девятьсот семидесятых годов`;
after any other number `г` is the gram (`5 г. соли` is `пять граммов соли`). The form
is chosen by rules over the word before a number and the word after it (the top of the
file lists them and what they do not see); a number they say nothing of is the cardinal
in the nominative, which is how espeak-ng reads every number. In words, a number is
stressed like any other word, in the data and at inference. Reading the
numbers, abbreviations and symbols is left to espeak-ng, which does it in the language.
It takes `strip_edges=False` for a chunk of a text stream, like `english_normalizer`.

Nine languages have a front end of their own, because espeak-ng has no reader for
the script or one that is too wrong to train on: Mandarin (pypinyin), Japanese
(Open JTalk), Cantonese (ToJyutping), Thai (PyThaiNLP), Hebrew (ReNikud), Arabic (CATT
diacritizer, then espeak-ng), Maltese, Mongolian and Burmese (Epitran). They return the
same structure as `EspeakG2P`; lexical tones are tone letters on the vowel of the
syllable (`a˥˩`), as the tones of Vietnamese are. Thai is read by thaig2p v2 of
PyThaiNLP (`pythainlp/thaig2p-v2.0`, a transformer the `transformers` pipeline runs on
the CPU, the words of a clause in one batch; downloaded on first use), with the first
thaig2p model where v2 fails.

Some voices of espeak-ng do not know a letter of their script and spell the word that
has it by the names of its letters; `_FORM_REWRITES` gives them a letter they read
(Odia wa ୱ as va ଵ, Macedonian and Serbian ѐ and ѝ without the accent), and
`_VOWEL_WORDS` the vowel of a word of one vowel letter that the voice reads as the name
of the letter (Assamese and Bengali ই, উ). The Amharic and Tigrinya voices get the usual
form of a few rare syllables (ዏ, ዯ, ጏ, ፇ) and their numerals in digits (`geez_number`),
the Tatar voice the Cyrillic letters of Latin look-alikes in a Cyrillic word
(`cyrillic_word`). `respell` writes the phonemes of a voice as the language has them
(Oromo: "Φ" is "pʼ", "ð" is "ɗ"), and a glottal stop goes where Oromo writes an apostrophe
(`EspeakG2P._glottal_stops`; the voice says nothing for it).

`EspeakG2P` phonemizes a clause at a time, so every word is read in context, and hands
the phonemes back word by word. Where espeak-ng does not return one group per word - a
number read as several words, a preposition glued to the next word - the word
boundaries come from an edit-distance alignment with the words read one at a time
(`project_words`). It runs the espeak-ng 1.52 of the `espeakng-loader` wheel, bound
next to the library of the system (`_LibESpeak.bundled`): the two read English
differently ("four" is "foːɹ" in 1.50, "fɔːɹ" in 1.52), and English inference keeps the
one it was trained with. A multilingual model uses both in one process.

At inference `voxtream/utils/generator/text.py` reads English with `english_normalizer`
and `ESpeak` and every other language of a multilingual model with
`build_g2p` (`LanguageFrontends`); Russian words get their stress from RUAccent there
(`ru/stress.py`) when the package is installed.
