import argparse
import json
import warnings
from itertools import repeat
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import soundfile as sf

from voxtream.config import SpeechGeneratorConfig
from voxtream.generator import SpeechGenerator
from voxtream.utils.generator import (
    existing_file,
    set_seed,
    text_generator,
)
from voxtream.utils.generator.setup import model_languages
from voxtream.utils.text.languages import language_name


def print_languages(config: SpeechGeneratorConfig) -> None:
    """The languages of the model of the config, a code and a name a line."""
    languages = model_languages(config)
    if not languages:
        print(f"{config.model_repo} speaks English alone (no --language)")
        return
    for code in sorted(languages, key=language_name):
        print(f"{code:4s} {language_name(code)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-pa",
        "--prompt-audio",
        type=existing_file,
        help="Path to the prompt audio file (5-10 sec of target voice. Max 20 sec).",
        default="assets/audio/english_male.flac",
    )
    parser.add_argument(
        "-t",
        "--text",
        type=str,
        help="Text to be synthesized (Max 1000 characters).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        help="Path to the output audio file",
        default="output.wav",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=existing_file,
        help="Path to the config file",
        default="configs/generator.json",
    )
    parser.add_argument(
        "--spk-rate-config",
        type=existing_file,
        help="Path to the speaking rate config file",
        default="configs/speaking_rate.json",
    )
    parser.add_argument(
        "--spk-rate",
        type=float,
        help="Speaking rate (syllables per second)",
        default=None,
    )
    parser.add_argument(
        "-fs", "--full-stream", action="store_true", help="Enables full-streaming mode"
    )
    parser.add_argument(
        "-pe",
        "--prompt-enhancement",
        action="store_true",
        help="Enables prompt enhancement",
    )
    parser.add_argument(
        "-l",
        "--language",
        type=str,
        default=None,
        help="Language of the text for a multilingual model, by its code (de, fr, "
        "cmn, ...; see --list-languages); English if not given. The prompt may be of "
        "another language.",
    )
    parser.add_argument(
        "--list-languages",
        action="store_true",
        help="Print the languages of the model of the config and exit",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = SpeechGeneratorConfig(**json.load(f))
    if args.list_languages:
        print_languages(config)
        return

    set_seed()

    with open(args.spk_rate_config) as f:
        spk_rate_config = json.load(f)

    # the backend (`gguf`, `gguf_dir`) and the CPU threads come from the config
    speech_generator = SpeechGenerator(config, spk_rate_config)

    if args.text is None:
        speech_generator.logger.error("No text provided.")
        exit(0)

    speaking_rate = repeat(args.spk_rate) if args.spk_rate is not None else None

    speech_stream = speech_generator.generate_stream(
        prompt_audio_path=Path(args.prompt_audio),
        text=text_generator(args.text) if args.full_stream else args.text,
        speaking_rate=speaking_rate,
        enhance_prompt=args.prompt_enhancement,
        language=args.language,
    )

    audio_frames = [audio_frame for audio_frame, _ in speech_stream]
    sf.write(args.output, np.concatenate(audio_frames), config.mimi_sr)
    speech_generator.logger.info(f"Audio saved to {args.output}")


if __name__ == "__main__":
    main()
