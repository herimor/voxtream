"""
The languages of the multilingual data pipeline.

One row per language of the data plan: how its text becomes phonemes and which model
aligns its words. `code` is the key every stage uses (ISO 639-1 where there is one).

  g2p       `espeak` - espeak-ng does it all (`voice` is the espeak voice);
            anything else names a front end of `voxtream.utils.text.g2p` that reads the
            script itself (`voice` is then what that front end needs, if anything)
  aligner   `seamless` (UnitY2 aligner, 38 languages) or `mms` (MMS forced aligner on
            romanized text, any language); `aligner_code` is the ISO 639-3 code the
            model or the romanizer knows the language by
"""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    iso3: str
    g2p: str
    voice: Optional[str]
    aligner: str
    aligner_code: str


_ROWS = [
    # code, name, iso3, g2p, voice, aligner, aligner code
    ("af", "Afrikaans", "afr", "espeak", "af", "mms", "afr"),
    ("am", "Amharic", "amh", "espeak", "am", "mms", "amh"),
    ("ar", "Arabic", "ara", "catt", "ar", "seamless", "arb"),
    ("as", "Assamese", "asm", "espeak", "as", "mms", "asm"),
    ("az", "Azerbaijani", "aze", "espeak", "az", "mms", "aze"),
    ("ba", "Bashkir", "bak", "espeak", "ba", "mms", "bak"),
    ("be", "Belarusian", "bel", "espeak", "be", "mms", "bel"),
    ("bg", "Bulgarian", "bul", "espeak", "bg", "mms", "bul"),
    ("bn", "Bengali", "ben", "espeak", "bn", "seamless", "ben"),
    ("bs", "Bosnian", "bos", "espeak", "bs", "mms", "bos"),
    ("ca", "Catalan", "cat", "espeak", "ca", "seamless", "cat"),
    ("cmn", "Mandarin", "cmn", "pypinyin", None, "seamless", "cmn"),
    ("cs", "Czech", "ces", "espeak", "cs", "seamless", "ces"),
    ("cy", "Welsh", "cym", "espeak", "cy", "seamless", "cym"),
    ("da", "Danish", "dan", "espeak", "da", "seamless", "dan"),
    ("de", "German", "deu", "espeak", "de", "seamless", "deu"),
    ("el", "Greek", "ell", "espeak", "el", "mms", "ell"),
    ("en", "English", "eng", "espeak", "en-us", "seamless", "eng"),
    ("es", "Spanish", "spa", "espeak", "es-419", "seamless", "spa"),
    ("et", "Estonian", "est", "espeak", "et", "seamless", "est"),
    ("eu", "Basque", "eus", "espeak", "eu", "mms", "eus"),
    ("fa", "Persian", "fas", "espeak", "fa", "seamless", "pes"),
    ("fi", "Finnish", "fin", "espeak", "fi", "seamless", "fin"),
    ("fr", "French", "fra", "espeak", "fr-fr", "seamless", "fra"),
    ("ga", "Irish", "gle", "espeak", "ga", "mms", "gle"),
    ("gn", "Guarani", "grn", "espeak", "gn", "mms", "grn"),
    ("gu", "Gujarati", "guj", "espeak", "gu", "mms", "guj"),
    ("haw", "Hawaiian", "haw", "espeak", "haw", "mms", "haw"),
    ("he", "Hebrew", "heb", "renikud", None, "mms", "heb"),
    ("hi", "Hindi", "hin", "espeak", "hi", "seamless", "hin"),
    ("hr", "Croatian", "hrv", "espeak", "hr", "mms", "hrv"),
    ("hu", "Hungarian", "hun", "espeak", "hu", "mms", "hun"),
    ("hy", "Armenian", "hye", "espeak", "hy", "mms", "hye"),
    ("id", "Indonesian", "ind", "espeak", "id", "seamless", "ind"),
    ("is", "Icelandic", "isl", "espeak", "is", "mms", "isl"),
    ("it", "Italian", "ita", "espeak", "it", "seamless", "ita"),
    ("ja", "Japanese", "jpn", "openjtalk", None, "seamless", "jpn"),
    ("ka", "Georgian", "kat", "espeak", "ka", "mms", "kat"),
    ("kk", "Kazakh", "kaz", "espeak", "kk", "mms", "kaz"),
    ("kn", "Kannada", "kan", "espeak", "kn", "seamless", "kan"),
    ("ko", "Korean", "kor", "espeak", "ko", "seamless", "kor"),
    ("kok", "Konkani", "kok", "espeak", "kok", "mms", "kok"),
    ("ku", "Kurdish (Kurmanji)", "kmr", "espeak", "ku", "mms", "kmr"),
    ("ky", "Kyrgyz", "kir", "espeak", "ky", "mms", "kir"),
    ("lb", "Luxembourgish", "ltz", "espeak", "lb", "mms", "ltz"),
    ("lt", "Lithuanian", "lit", "espeak", "lt", "mms", "lit"),
    ("ltg", "Latgalian", "ltg", "espeak", "ltg", "mms", "ltg"),
    ("lv", "Latvian", "lav", "espeak", "lv", "mms", "lav"),
    ("mi", "Maori", "mri", "espeak", "mi", "mms", "mri"),
    ("mk", "Macedonian", "mkd", "espeak", "mk", "mms", "mkd"),
    ("ml", "Malayalam", "mal", "espeak", "ml", "mms", "mal"),
    ("mn", "Mongolian", "mon", "epitran", "mon-Cyrl-bab", "mms", "mon"),
    ("mr", "Marathi", "mar", "espeak", "mr", "mms", "mar"),
    ("ms", "Malay", "msa", "espeak", "ms", "mms", "msa"),
    ("mt", "Maltese", "mlt", "epitran", "mlt-Latn", "seamless", "mlt"),
    ("my", "Burmese", "mya", "epitran", "mya-Mymr", "mms", "mya"),
    ("nb", "Norwegian Bokmal", "nob", "espeak", "nb", "mms", "nob"),
    ("ne", "Nepali", "nep", "espeak", "ne", "mms", "nep"),
    ("nl", "Dutch", "nld", "espeak", "nl", "seamless", "nld"),
    ("om", "Oromo", "orm", "espeak", "om", "mms", "orm"),
    ("or", "Odia", "ory", "espeak", "or", "mms", "ory"),
    ("pa", "Punjabi", "pan", "espeak", "pa", "mms", "pan"),
    ("pl", "Polish", "pol", "espeak", "pl", "seamless", "pol"),
    ("pt", "Portuguese", "por", "espeak", "pt-br", "seamless", "por"),
    ("ro", "Romanian", "ron", "espeak", "ro", "seamless", "ron"),
    ("ru", "Russian", "rus", "espeak", "ru", "seamless", "rus"),
    ("sd", "Sindhi", "snd", "espeak", "sd", "mms", "snd"),
    ("si", "Sinhala", "sin", "espeak", "si", "mms", "sin"),
    ("sk", "Slovak", "slk", "espeak", "sk", "seamless", "slk"),
    ("sl", "Slovenian", "slv", "espeak", "sl", "mms", "slv"),
    ("sq", "Albanian", "sqi", "espeak", "sq", "mms", "sqi"),
    ("sr", "Serbian", "srp", "espeak", "sr", "mms", "srp"),
    ("sv", "Swedish", "swe", "espeak", "sv", "seamless", "swe"),
    ("sw", "Swahili", "swh", "espeak", "sw", "seamless", "swh"),
    ("ta", "Tamil", "tam", "espeak", "ta", "seamless", "tam"),
    ("te", "Telugu", "tel", "espeak", "te", "seamless", "tel"),
    ("th", "Thai", "tha", "pythainlp", None, "seamless", "tha"),
    ("ti", "Tigrinya", "tir", "espeak", "ti", "mms", "tir"),
    ("tn", "Setswana", "tsn", "espeak", "tn", "mms", "tsn"),
    ("tr", "Turkish", "tur", "espeak", "tr", "seamless", "tur"),
    ("tt", "Tatar", "tat", "espeak", "tt", "mms", "tat"),
    ("ug", "Uyghur", "uig", "espeak", "ug", "mms", "uig"),
    ("uk", "Ukrainian", "ukr", "espeak", "uk", "seamless", "ukr"),
    ("ur", "Urdu", "urd", "espeak", "ur", "seamless", "urd"),
    ("uz", "Uzbek", "uzn", "espeak", "uz", "seamless", "uzn"),
    ("vi", "Vietnamese", "vie", "espeak", "vi", "seamless", "vie"),
    ("yue", "Cantonese", "yue", "jyutping", None, "mms", "yue"),
]

LANGUAGES: Dict[str, Language] = {row[0]: Language(*row) for row in _ROWS}


def get_language(code: str) -> Language:
    """The row of `code`; a regional code (`pt-br`, `es_419`) falls back to its language."""
    key = code.lower().replace("_", "-")
    if key in LANGUAGES:
        return LANGUAGES[key]
    base = key.split("-")[0]
    if base in LANGUAGES:
        return LANGUAGES[base]
    raise KeyError(f"language {code!r} is not in the data plan")


def language_name(code: str) -> str:
    """The name of `code` ("German" for "de"); the code itself when it has none."""
    try:
        return get_language(code).name
    except KeyError:
        return code
