"""
The gradio demo of VoXtream3, the multilingual model: built-in voices of every
language (`herimor/voxtream3-prompts`) or an own prompt, the language of the text or
"Auto", which detects the language of each word. VoXtream2, 2.1 and 2.5 have their
own demo, `voxtream.app_voxtream2` (`voxtream2-app`).
"""

import argparse
import warnings
from typing import List, Mapping, Sequence, Tuple

warnings.filterwarnings("ignore", category=UserWarning)

import gradio as gr

from voxtream.config import SpeechGeneratorConfig
from voxtream.generator import SpeechGenerator
from voxtream.resources import find_file
from voxtream.utils.app import (
    CUSTOM_CSS,
    AppConfig,
    BuiltinVoices,
    PromptCache,
    build_low_latency_audio_head,
    load_app_config,
    load_default_texts,
)
from voxtream.utils.app_demo import (
    DemoControls,
    add_common_args,
    advanced_options,
    build_generation_runner,
    describe_backend,
    encode_prompts,
    generation_outputs,
    generation_panel,
    load_generator,
    open_prompt_cache,
    output_components,
    own_gradio_temp_dir,
    prompt_enhancement_available,
    require_fast_backend,
    require_model,
    wire_generation_controls,
)
from voxtream.utils.generator.text import ENGLISH, resolve_language
from voxtream.utils.text.language_detection import LanguageDetector
from voxtream.utils.text.languages import language_name

# where the voice of a generation comes from
VOICE_BUILTIN = "Default prompt"
VOICE_OWN = "Own prompt"
# the voice the page opens with
DEFAULT_VOICE_LANGUAGE = ENGLISH
DEFAULT_VOICE_GENDER = "male"
# the value of the text language that has it detected for each word
AUTO_LANGUAGE = "auto"
AUTO_LANGUAGE_CHOICE = ("Auto (detect the language of each word)", AUTO_LANGUAGE)
LANGUAGE_INFO = (
    "The text is spoken in this language, in the voice of the prompt, whatever "
    "language it is in."
)
AUTO_LANGUAGE_INFO = (
    "Auto: the language is detected for each word, so the text may switch language "
    "(code switching)."
)
# above the language of the text: what to choose
LANGUAGE_CHOICE_NOTE = (
    "Choose **Auto** to have the language of the text detected, or a specific "
    "language. For a text that switches between languages (code switching), "
    "choose **Auto**."
)
# only Russian takes a written stress (`ru.stress.split_written_stress`)
STRESS_INFO = "Russian: a + before a vowel sets the stress of its word (зам+ок)."


def text_info(code: str | None) -> str:
    """The description of the text box for the language of the text: the note on
    the written stress with Russian alone; empty hides it."""
    return STRESS_INFO if code == "ru" else ""


def demo_app(
    config: SpeechGeneratorConfig,
    app_config: AppConfig,
    synthesize_fn,
    controls: DemoControls,
    languages: Sequence[Tuple[str, str]],
    default_language: str | None = None,
    voices: BuiltinVoices | None = None,
    default_texts: Mapping[str, str] | None = None,
    prompt_enhancement_available: bool = True,
    auto_language: bool = False,
) -> gr.Blocks:
    """
    Args:
        synthesize_fn: `build_synthesize_fn`
        controls: the state behind the page's controls
        languages: `(name, code)` of the languages of the model (`language_choices`)
        default_language: the language the page opens with
        voices: the built-in voices; without any the page takes an own prompt alone
        default_texts: the sentence of each language the text box is filled with
        prompt_enhancement_available: offer the enhancement of the prompt (on a GPU)
        auto_language: offer "Auto", which detects the language of each word
    """
    voices = voices or BuiltinVoices()
    default_texts = dict(default_texts or {})
    # a text equal to one of these is the page's and not the user's, so it is
    # replaced when the language changes
    page_texts = {text.strip() for text in default_texts.values()}
    language_names = {code: name for name, code in languages}

    def default_text(code: str | None) -> str:
        return default_texts.get(code or "", default_texts.get(ENGLISH, ""))

    def unedited(text: str | None) -> bool:
        return not text or not text.strip() or text.strip() in page_texts

    voice_languages = voices.languages()
    builtin = bool(voice_languages)
    if builtin:
        voice_language_value = (
            DEFAULT_VOICE_LANGUAGE
            if DEFAULT_VOICE_LANGUAGE in voice_languages
            else voice_languages[0]
        )
        initial_voice = voices.get(voice_language_value, DEFAULT_VOICE_GENDER)
    else:
        voice_language_value, initial_voice = None, None
    initial_language = default_language
    if builtin and voice_language_value in language_names:
        initial_language = voice_language_value
    initial_text = default_text(initial_language or ENGLISH)
    text_language_choices = ([AUTO_LANGUAGE_CHOICE] if auto_language else []) + list(
        languages
    )

    with gr.Blocks(
        css=CUSTOM_CSS,
        head=build_low_latency_audio_head(app_config),
        title="VoXtream3",
    ) as demo:
        gr.Markdown("# VoXtream3 TTS demo")

        with gr.Row(equal_height=True, elem_id="cols"):
            with gr.Column(scale=1, elem_id="left-col"):
                voice_source = gr.Radio(
                    choices=[VOICE_BUILTIN, VOICE_OWN],
                    value=VOICE_BUILTIN if builtin else VOICE_OWN,
                    label="Voice",
                    visible=builtin,
                )
                with gr.Group(visible=builtin) as builtin_group:
                    with gr.Row():
                        voice_language = gr.Dropdown(
                            choices=language_choices(voice_languages),
                            value=voice_language_value,
                            label="Language of the voice",
                            filterable=True,
                            visible=len(voice_languages) > 1,
                            scale=1,
                        )
                        voice_gender = gr.Radio(
                            choices=[("Male", "male"), ("Female", "female")],
                            value=initial_voice.gender if initial_voice else "male",
                            label="Gender",
                            scale=1,
                            min_width=200,
                            elem_id="voice-gender",
                        )
                    voice_preview = gr.Audio(
                        value=str(initial_voice.path) if initial_voice else None,
                        type="filepath",
                        label="Voice preview",
                        interactive=False,
                        show_download_button=False,
                        show_share_button=False,
                    )
                prompt_audio = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label=(
                        "Prompt audio (3-10 sec of target voice. "
                        f"Max {config.max_prompt_sec} sec)"
                    ),
                    visible=not builtin,
                )
                options = advanced_options(prompt_enhancement_available)

            with gr.Column(scale=1, elem_id="right-col"):
                gr.Markdown(LANGUAGE_CHOICE_NOTE, visible=auto_language)
                language = gr.Dropdown(
                    choices=text_language_choices,
                    value=initial_language,
                    label="Language of the text",
                    info=LANGUAGE_INFO,
                    filterable=True,
                )
                target_text = gr.Textbox(
                    lines=4,
                    max_length=config.max_phone_tokens,
                    value=initial_text,
                    label=(
                        "Target text (Required, "
                        f"max {config.max_phone_tokens} chars)"
                    ),
                    info=text_info(initial_language),
                    placeholder="What you want the model to say",
                )
                detection_msg = gr.Markdown("", visible=False)
                output_audio, stream_audio = output_components(app_config)

        panel = generation_panel(
            app_config, submit_interactive=builtin and bool(initial_text.strip())
        )
        wire_generation_controls(controls, options, panel)

        def validate_inputs(source, audio, ttext):
            if source != VOICE_BUILTIN and not audio:
                return gr.update(
                    visible=True, value="⚠️ Please provide a prompt audio."
                ), gr.update(interactive=False)
            if not ttext or not ttext.strip():
                return gr.update(
                    visible=True, value="⚠️ Please provide target text."
                ), gr.update(interactive=False)
            return gr.update(visible=False, value=""), gr.update(interactive=True)

        validation = dict(
            fn=validate_inputs,
            inputs=[voice_source, prompt_audio, target_text],
            outputs=[panel.validation_msg, panel.submit_btn],
        )

        # the voice: a built-in one or the user's own prompt
        def show_voice_source(source):
            own = source != VOICE_BUILTIN
            return gr.update(visible=not own), gr.update(visible=own)

        voice_source.change(
            fn=show_voice_source,
            inputs=voice_source,
            outputs=[builtin_group, prompt_audio],
            queue=False,
        ).then(**validation, queue=False)

        def preview_voice(code, gender):
            voice = voices.get(code, gender)
            return gr.update(value=str(voice.path) if voice else None)

        for control in (voice_language, voice_gender):
            control.change(
                fn=preview_voice,
                inputs=[voice_language, voice_gender],
                outputs=voice_preview,
                queue=False,
            )

        def select_voice_language(code):
            """A voice of another language sets the language of the text to its own
            (Auto included) and the text to that language's sentence, whatever the
            text was; the text language may then be changed on its own."""
            if code not in default_texts and ENGLISH in language_names:
                code = ENGLISH  # no sentence of the language: the English one
            if code not in language_names:
                return gr.update(), gr.update(value=default_text(code))
            return gr.update(value=code), gr.update(value=default_text(code))

        # `input`: the user's choice and not a value set by the page
        voice_language.input(
            fn=select_voice_language,
            inputs=voice_language,
            outputs=[language, target_text],
            queue=False,
        )

        def select_text_language(code, text):
            if code == AUTO_LANGUAGE or code not in default_texts or not unedited(text):
                return gr.update()
            return gr.update(value=default_texts[code])

        language.input(
            fn=select_text_language,
            inputs=[language, target_text],
            outputs=target_text,
            queue=False,
        )
        language.change(
            fn=lambda code: (
                gr.update(
                    info=AUTO_LANGUAGE_INFO if code == AUTO_LANGUAGE else LANGUAGE_INFO
                ),
                gr.update(info=text_info(code)),
            ),
            inputs=language,
            outputs=[language, target_text],
            queue=False,
        )

        for inp in [prompt_audio, target_text]:
            inp.change(**validation)

        def prepare_generation(speaking_rate, enable_rate):
            return (
                *controls.prepare_generation(speaking_rate, enable_rate),
                gr.update(visible=False, value=""),
            )

        outputs = [
            *generation_outputs(output_audio, stream_audio, options, panel),
            detection_msg,
        ]
        panel.submit_btn.click(
            fn=prepare_generation,
            inputs=[panel.speaking_rate_control, options.enable_speaking_rate],
            outputs=outputs,
            show_progress="hidden",
        ).then(
            fn=synthesize_fn,
            inputs=[
                prompt_audio,
                target_text,
                options.prompt_enhancement,
                options.voice_activity_detection,
                options.streaming_input,
                panel.speaking_rate_control,
                options.enable_speaking_rate,
                panel.generation_session,
                language,
                voice_source,
                voice_language,
                voice_gender,
            ],
            outputs=outputs,
        )

        def clear_generation(session_id):
            return (
                *controls.clear_generation(session_id),
                gr.update(visible=False, value=""),
            )

        panel.clear_btn.click(
            fn=clear_generation,
            inputs=panel.generation_session,
            outputs=[
                prompt_audio,
                target_text,
                output_audio,
                panel.validation_msg,
                panel.submit_btn,
                options.enable_speaking_rate,
                panel.rate_plot,
                panel.text_progress,
                stream_audio,
                panel.pause_btn,
                panel.resume_btn,
                panel.stop_btn,
                panel.generation_session,
                detection_msg,
            ],
        )

    return demo


def build_synthesize_fn(
    config: SpeechGeneratorConfig,
    app_config: AppConfig,
    speech_generator: SpeechGenerator,
    controls: DemoControls,
    prompt_cache: PromptCache | None = None,
    voices: BuiltinVoices | None = None,
    language_detector=None,
    prompt_enhancement_available: bool = True,
):
    """
    The generation of the page: a generator of updates of `demo_app`'s outputs.
    `voices` are the built-in voices, `language_detector` the `LanguageDetector`
    behind the "Auto" language (None: Auto takes the default language).
    """
    run_generation = build_generation_runner(
        config, app_config, speech_generator, controls, prompt_cache
    )
    voices = voices or BuiltinVoices()
    language_names = dict(
        (code, name) for name, code in language_choices(speech_generator.languages)
    )

    def detect_language(text, prior):
        """
        The text as the pieces of each language, its language and a line of the page
        that names what was found; None for the text when it has a language the model
        cannot speak.
        """
        if language_detector is None:
            return text, None, gr.update()
        detection = language_detector.detect(text, prior=prior)
        for warning in detection.warnings:
            gr.Warning(warning)
        if detection.error:
            gr.Warning(detection.error)
            return None, None, gr.update(visible=True, value=f"⚠️ {detection.error}")
        found = list(
            dict.fromkeys(
                [
                    *([detection.language] if detection.language else []),
                    *(code for code, _ in detection.spans),
                ]
            )
        )
        names = ", ".join(language_names.get(code, code) for code in found)
        if names:
            gr.Info(f"Detected: {names}")
        return (
            detection.spans,
            detection.language,
            gr.update(
                visible=bool(names),
                value=f"Detected language{'s' if len(found) > 1 else ''}: {names}",
            ),
        )

    def synthesize_fn(
        prompt_audio_path,
        target_text,
        prompt_enhancement,
        voice_activity_detection,
        streaming_input,
        speaking_rate_control,
        enable_speaking_rate=True,
        generation_session_id="",
        language=None,
        voice_source=VOICE_OWN,
        voice_language=None,
        voice_gender=None,
    ):
        """
        The updates of the page's outputs, the line on the detected languages last.
        The prompt is the built-in voice of `voice_language` and `voice_gender` when
        `voice_source` says so, else the audio of the page.
        """
        prior = cache_name = None
        if voice_source == VOICE_BUILTIN:
            voice = voices.get(voice_language, voice_gender)
            prompt_audio_path = str(voice.path) if voice else None
            prior = voice.language if voice else None
            cache_name = voice.name if voice else None
            if voice is None:
                gr.Warning("No default prompt of this language: choose another one.")
        if not prompt_enhancement_available:
            prompt_enhancement = False
        note = gr.update()
        target_text = target_text or ""
        language = language or None  # a cleared selector: the default language
        if language == AUTO_LANGUAGE:
            if target_text and target_text.strip():
                target_text, language, note = detect_language(target_text, prior)
            else:
                language = None
        first = True
        for update in run_generation(
            prompt_audio_path,
            target_text,
            prompt_enhancement,
            voice_activity_detection,
            streaming_input,
            speaking_rate_control,
            enable_speaking_rate,
            generation_session_id,
            language,
            cache_name,
        ):
            yield (*update, note if first else gr.update())
            first = False

    return synthesize_fn


def parse_args(argv=None):
    parser = add_common_args(
        argparse.ArgumentParser(description="The gradio demo of VoXtream3"),
        default_config="configs/generator.json",
        cache_help="the built-in voices (--prompts)",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default="herimor/voxtream3-prompts",
        help="The built-in voices: a dataset on the HuggingFace Hub or a local "
        "directory, with <language>/{male,female}.flac and metadata.jsonl. Empty "
        "leaves the page with the user's own prompt alone",
    )
    parser.add_argument(
        "--default-texts",
        type=str,
        default="assets/default_texts.json",
        help="The sentence of each language the text box is filled with "
        '({"languages": {"<code>": "<sentence>"}}); a language it lacks takes the '
        "English one",
    )
    return parser.parse_args(argv)


def language_choices(languages: Sequence[str]) -> List[Tuple[str, str]]:
    """`(name, code)` of the languages of a model for the page, by name."""
    return sorted((f"{language_name(code)} ({code})", code) for code in languages)


def load_voices(args, languages: Sequence[str]) -> BuiltinVoices:
    """The built-in voices of `--prompts` of the model's languages; none when they
    cannot be had."""
    if not args.prompts:
        return BuiltinVoices()
    try:
        voices = BuiltinVoices.load(args.prompts, list(languages))
    except Exception as exc:  # no network, no such dataset: the page goes on without
        print(f"No built-in voices from {args.prompts}: {exc}")
        return BuiltinVoices()
    print(f"Built-in voices: {len(voices)} from {args.prompts}")
    return voices


def build_prompt_cache(args) -> None:
    """Encode the built-in voices into the cache."""
    speech_generator = load_generator(args)
    require_model(speech_generator, multilingual=True)
    cache = PromptCache(args.prompt_cache_dir, speech_generator.config)
    voices = load_voices(args, speech_generator.languages)
    # a built-in voice reaches the generator as its own file
    encode_prompts(
        speech_generator, cache, [(str(voice.path), voice.name) for voice in voices]
    )


def build_demo(args) -> gr.Blocks:
    own_gradio_temp_dir()
    app_config = load_app_config(args.app_config)
    speech_generator = load_generator(args)
    require_model(speech_generator, multilingual=True)
    require_fast_backend(speech_generator)
    languages = speech_generator.languages
    config = speech_generator.config
    print(f"Languages: {len(languages)} ({' '.join(languages)})")
    print(f"Backend: {describe_backend(speech_generator)}")
    prompt_cache = open_prompt_cache(args, config)

    voices = load_voices(args, languages)
    default_texts = load_default_texts(find_file(args.default_texts), languages)
    enhancement = prompt_enhancement_available(speech_generator)
    language_detector = LanguageDetector(
        model_languages=speech_generator.languages,
        logger=speech_generator.logger,
    )
    language_detector.load()  # now, so the first "Auto" does not wait for it
    if "ru" in languages:
        # RUAccent takes seconds to load: now rather than in the first Russian request
        speech_generator.ctx.frontends.russian_stress("Привет", ["Привет"])

    controls = DemoControls(app_config)
    synthesize_fn = build_synthesize_fn(
        config,
        app_config,
        speech_generator,
        controls,
        prompt_cache=prompt_cache,
        voices=voices,
        language_detector=language_detector,
        prompt_enhancement_available=enhancement,
    )
    return demo_app(
        config,
        app_config,
        synthesize_fn,
        controls,
        languages=language_choices(languages),
        default_language=resolve_language(None, languages),
        voices=voices,
        default_texts=default_texts,
        prompt_enhancement_available=enhancement,
        auto_language=True,
    )


def main():
    args = parse_args()
    if args.build_prompt_cache:
        build_prompt_cache(args)
        return
    demo = build_demo(args)
    demo.queue(default_concurrency_limit=1).launch()


if __name__ == "__main__":
    main()
