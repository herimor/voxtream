"""
What the two gradio demos share: `voxtream.app` (VoXtream3, multilingual, built-in
voices) and `voxtream.app_voxtream2` (VoXtream2, 2.1 and 2.5, English).

- the generation of a page (`build_generation_runner`): the prompt (from the cache or
  encoded), the stages before the first frame, the stream of audio chunks, pause,
  stop and the speaking rate, and the final update,
- the state of the page's controls and their handlers (`DemoControls`), the
  components every page has (`advanced_options`, `output_components`,
  `generation_panel`) and their wiring (`wire_generation_controls`),
- the command line (`add_common_args`), the generator and its backend
  (`load_generator`, `describe_backend`, `require_model`), the prompt cache
  (`open_prompt_cache`, `encode_prompts`), the examples (`load_examples`) and the
  temporary folder of gradio (`own_gradio_temp_dir`).
"""

import argparse
import getpass
import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import gradio as gr
import numpy as np
import soundfile as sf

from voxtream.config import SpeechGeneratorConfig
from voxtream.generator import (
    STAGE_GENERATION,
    STAGE_MIMI,
    STAGE_PHONEMES,
    STAGE_SPEAKER,
    SpeechGenerator,
)
from voxtream.resources import find_file
from voxtream.utils.app import (
    AppConfig,
    GenerationControl,
    PromptCache,
    SharedGenerationState,
    SpeakingRateState,
    StageReporter,
    VisualizationState,
    empty_rate_plot,
    float32_to_int16,
    render_audio_stream,
    render_text_progress,
)
from voxtream.utils.generator import existing_file, text_generator
from voxtream.utils.generator.text import (
    build_text_progress_metadata,
    resolve_language,
    text_pieces,
)

# What the stream box says at each step before the first frame of a generation
STAGE_STATUS = {
    STAGE_MIMI: "Extracting Mimi codes of the prompt…",
    STAGE_SPEAKER: "Extracting the speaker embedding…",
    STAGE_PHONEMES: "Extracting phonemes…",
    STAGE_GENERATION: "Generating speech…",
}
CACHED_PROMPT_STATUS = "Prompt loaded from the cache…"
# the prompt options of the page as it opens, the settings the cache is built with
PROMPT_ENHANCEMENT_DEFAULT = False
VOICE_ACTIVITY_DETECTION_DEFAULT = False

# the demo of each kind of model, for the message of the wrong one
MULTILINGUAL_APP = "voxtream-app"
ENGLISH_APP = "voxtream2-app"


def generation_button_updates(running: bool, paused: bool = False):
    """Pause, resume and stop: hidden when idle, pause while running, resume and
    stop while paused."""
    if not running:
        return (
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
        )
    if paused:
        return (
            gr.update(visible=False),
            gr.update(visible=True, interactive=True),
            gr.update(visible=True, interactive=True),
        )
    return (
        gr.update(visible=True, interactive=True),
        gr.update(visible=False),
        gr.update(visible=False),
    )


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


class DemoControls:
    """
    The state behind the controls of a page and their handlers. Pause, resume, stop
    and the speaking rate go through `shared_generation_state` under the id of the
    page's generation, so they reach the worker running it whichever worker handles
    the click. The handlers' names are the names of their endpoints.
    """

    def __init__(self, app_config: AppConfig):
        self.app_config = app_config
        self.speaking_rate_state = SpeakingRateState(app_config.speaking_rate_default)
        self.generation_control = GenerationControl()
        self.shared_generation_state = SharedGenerationState()

    def prepare_generation(self, speaking_rate, enable_rate):
        """A new generation: the outputs of `generation_outputs`, emptied."""
        session_id = self.shared_generation_state.create(speaking_rate)
        self.generation_control.start()
        self.speaking_rate_state.start(speaking_rate)
        return (
            gr.update(value=None, visible=False),
            gr.update(interactive=False),
            empty_rate_plot(self.app_config, show_target=enable_rate),
            render_text_progress(self.app_config, None),
            render_audio_stream(self.app_config, session_id=session_id),
            *generation_button_updates(running=True),
            session_id,
        )

    def pause_generation(self, session_id):
        self.generation_control.pause()
        self.shared_generation_state.pause(session_id)
        return generation_button_updates(running=True, paused=True)

    def resume_generation(self, session_id):
        self.generation_control.resume()
        self.shared_generation_state.resume(session_id)
        return generation_button_updates(running=True)

    def stop_generation(self, session_id):
        self.generation_control.stop()
        self.speaking_rate_state.stop()
        self.shared_generation_state.stop(session_id)
        return generation_button_updates(running=False)

    def clear_generation(self, session_id):
        """Stop the generation and empty the page: the prompt audio, the text, the
        synthesized audio, the validation line, submit, the speaking rate checkbox,
        the plot, the text progress, the stream, pause/resume/stop, the session."""
        self.stop_generation(session_id)
        return (
            gr.update(value=None),
            gr.update(value=""),
            gr.update(value=None, visible=False),
            gr.update(visible=False, value=""),
            gr.update(interactive=False),
            gr.update(interactive=True),
            empty_rate_plot(self.app_config),
            render_text_progress(self.app_config, None),
            render_audio_stream(self.app_config, session_id=uuid.uuid4().hex),
            *generation_button_updates(running=False),
            "",
        )

    def update_speaking_rate(self, value, session_id):
        self.speaking_rate_state.update(value)
        self.shared_generation_state.update_speaking_rate(session_id, value)


@dataclass
class AdvancedOptions:
    enable_speaking_rate: gr.Checkbox
    prompt_enhancement: gr.Checkbox
    prompt_enhancement_msg: gr.Markdown
    voice_activity_detection: gr.Checkbox
    streaming_input: gr.Checkbox


def advanced_options(prompt_enhancement_visible: bool = True) -> AdvancedOptions:
    """The "Advanced options" accordion, in the current column."""
    with gr.Accordion("Advanced options", open=False):
        enable_speaking_rate = gr.Checkbox(
            label="Use speaking rate control", value=True
        )
        prompt_enhancement = gr.Checkbox(
            label="Prompt enhancement",
            value=PROMPT_ENHANCEMENT_DEFAULT,
            visible=prompt_enhancement_visible,
        )
        prompt_enhancement_msg = gr.Markdown(
            "⚠️ First 3-5 runs may have higher latency due to model "
            "loading and warmup.",
            visible=False,
        )
        voice_activity_detection = gr.Checkbox(
            label="Voice activity detection",
            value=VOICE_ACTIVITY_DETECTION_DEFAULT,
        )
        streaming_input = gr.Checkbox(label="Streaming input", value=False)
    return AdvancedOptions(
        enable_speaking_rate,
        prompt_enhancement,
        prompt_enhancement_msg,
        voice_activity_detection,
        streaming_input,
    )


def output_components(app_config: AppConfig) -> Tuple[gr.Audio, gr.HTML]:
    """The synthesized audio (shown when a generation ends) and the stream box."""
    output_audio = gr.Audio(
        label="Synthesized audio",
        interactive=False,
        streaming=False,
        autoplay=False,
        show_download_button=True,
        show_share_button=False,
        visible=False,
    )
    stream_audio = gr.HTML(
        render_audio_stream(app_config), elem_id="audio-stream-container"
    )
    return output_audio, stream_audio


@dataclass
class GenerationPanel:
    clear_btn: gr.Button
    submit_btn: gr.Button
    pause_btn: gr.Button
    resume_btn: gr.Button
    stop_btn: gr.Button
    validation_msg: gr.Markdown
    speaking_rate_control: gr.Slider
    rate_plot: gr.HTML
    text_progress: gr.HTML
    generation_session: gr.State


def generation_panel(
    app_config: AppConfig, submit_interactive: bool = False
) -> GenerationPanel:
    """The buttons, the validation line, the speaking rate slider, its plot and the
    text progress, under the columns of the page."""
    with gr.Row():
        clear_btn = gr.Button("Clear", elem_id="clear", variant="secondary")
        submit_btn = gr.Button(
            "Submit",
            elem_id="submit",
            variant="primary",
            interactive=submit_interactive,
        )
        pause_btn = gr.Button(
            "Pause", elem_id="pause", variant="secondary", visible=False
        )
        resume_btn = gr.Button(
            "Resume", elem_id="resume", variant="primary", visible=False
        )
        stop_btn = gr.Button("Stop", elem_id="stop", variant="stop", visible=False)

    validation_msg = gr.Markdown("", visible=False)
    speaking_rate_control = gr.Slider(
        minimum=app_config.speaking_rate_min,
        maximum=app_config.speaking_rate_max,
        step=app_config.speaking_rate_step,
        value=app_config.speaking_rate_default,
        label="Speaking rate (SPS). Change the speed of speech synthesis in real-time. ",
    )
    rate_plot = gr.HTML(empty_rate_plot(app_config), elem_id="rate-plot-container")
    text_progress = gr.HTML(
        render_text_progress(app_config, None), elem_id="text-progress-container"
    )
    # the generation a page controls (`DemoControls`)
    generation_session = gr.State("")
    return GenerationPanel(
        clear_btn,
        submit_btn,
        pause_btn,
        resume_btn,
        stop_btn,
        validation_msg,
        speaking_rate_control,
        rate_plot,
        text_progress,
        generation_session,
    )


def generation_outputs(
    output_audio: gr.Audio,
    stream_audio: gr.HTML,
    options: AdvancedOptions,
    panel: GenerationPanel,
) -> list:
    """The outputs of a generation, in the order of the runner's updates."""
    return [
        output_audio,
        options.enable_speaking_rate,
        panel.rate_plot,
        panel.text_progress,
        stream_audio,
        panel.pause_btn,
        panel.resume_btn,
        panel.stop_btn,
        panel.generation_session,
    ]


def _player_js(action: str) -> str:
    return (
        "() => { if (window.voxtreamLowLatencyAudio) { "
        f"window.voxtreamLowLatencyAudio.{action}(); }} return []; }}"
    )


def wire_generation_controls(
    controls: DemoControls, options: AdvancedOptions, panel: GenerationPanel
) -> None:
    """The handlers of the speaking rate, the prompt enhancement note and pause,
    resume and stop; pause, resume and stop also act on the page's player."""
    options.enable_speaking_rate.change(
        fn=lambda enabled: gr.update(interactive=enabled),
        inputs=options.enable_speaking_rate,
        outputs=panel.speaking_rate_control,
    )
    options.prompt_enhancement.change(
        fn=lambda enabled: gr.update(visible=enabled),
        inputs=options.prompt_enhancement,
        outputs=options.prompt_enhancement_msg,
    )
    for event in (
        panel.speaking_rate_control.input,
        panel.speaking_rate_control.release,
    ):
        event(
            fn=controls.update_speaking_rate,
            inputs=[panel.speaking_rate_control, panel.generation_session],
            queue=False,
            show_progress="hidden",
        )
    buttons = [panel.pause_btn, panel.resume_btn, panel.stop_btn]
    for button, handler, action in (
        (panel.pause_btn, controls.pause_generation, "pause"),
        (panel.resume_btn, controls.resume_generation, "resume"),
        (panel.stop_btn, controls.stop_generation, "stop"),
    ):
        button.click(
            fn=handler,
            inputs=panel.generation_session,
            outputs=buttons,
            js=_player_js(action),
            queue=False,
        )


# ---------------------------------------------------------------------------
# the generation
# ---------------------------------------------------------------------------


def build_generation_runner(
    config: SpeechGeneratorConfig,
    app_config: AppConfig,
    speech_generator: SpeechGenerator,
    controls: DemoControls,
    prompt_cache: Optional[PromptCache] = None,
):
    """
    The generation of a page: a generator of updates of `generation_outputs`.

    It takes the prompt audio, the text, prompt enhancement, VAD, streaming input,
    the speaking rate, whether it is controlled, the id of the generation
    (`DemoControls.prepare_generation`), the language of the text (None: the model's
    default, or English for a model without languages) and the name of the prompt in
    the cache (None: its file's stem).
    """
    chunk_size = int(config.mimi_sr * app_config.min_chunk_sec)
    speaking_rate_state = controls.speaking_rate_state
    generation_control = controls.generation_control
    shared_generation_state = controls.shared_generation_state

    def run_generation(
        prompt_audio_path,
        target_text,
        prompt_enhancement,
        voice_activity_detection,
        streaming_input,
        speaking_rate_control,
        enable_speaking_rate=True,
        generation_session_id="",
        language=None,
        cache_name=None,
    ):
        # the language as the model knows it: None for a model of English alone
        language = resolve_language(language, speech_generator.languages)
        if language is not None and not isinstance(target_text, str):
            # a piece of a language the model does not have: said, and nothing is run
            try:
                text_pieces(target_text, language, speech_generator.languages)
            except ValueError as error:
                gr.Warning(str(error))
                target_text = ""
        control_session_id = generation_session_id or shared_generation_state.create(
            speaking_rate_control
        )
        stream_session_id = control_session_id or uuid.uuid4().hex
        stream_seq = 0

        if not prompt_audio_path or not target_text:
            speaking_rate_state.stop()
            generation_control.finish()
            shared_generation_state.finish(control_session_id)
            yield (
                gr.update(value=None, visible=False),
                gr.update(interactive=True),
                empty_rate_plot(app_config, show_target=enable_speaking_rate),
                render_text_progress(app_config, None),
                render_audio_stream(app_config, session_id=stream_session_id),
                *generation_button_updates(running=False),
                control_session_id,
            )
            return

        if shared_generation_state.is_stopped(control_session_id):
            speaking_rate_state.stop()
            generation_control.finish()
            shared_generation_state.finish(control_session_id)
            yield (
                gr.update(value=None, visible=False),
                gr.update(interactive=True),
                empty_rate_plot(app_config, show_target=enable_speaking_rate),
                render_text_progress(app_config, None),
                render_audio_stream(
                    app_config,
                    session_id=stream_session_id,
                    active=False,
                    final=True,
                ),
                *generation_button_updates(running=False),
                control_session_id,
            )
            return

        speaking_rate_state.ensure_started(speaking_rate_control)
        speaking_rate_gen = (
            shared_generation_state.speaking_rate_values(
                control_session_id, speaking_rate_control
            )
            if enable_speaking_rate
            else None
        )
        text_metadata = build_text_progress_metadata(
            target_text,
            config=config,
            phonemizer=speech_generator.ctx.phonemizer,
            max_phone_tokens=config.max_phone_tokens,
            **(
                dict(
                    language=language,
                    frontends=speech_generator.ctx.frontends,
                    languages=speech_generator.languages,
                )
                if language is not None
                else {}
            ),
        )
        rate_window_sec = (
            config.spk_rate_window_sec
            if config.spk_rate_window_sec and config.spk_rate_window_sec > 0
            else app_config.plot_window_sec
        )
        frame_sec = config.mimi_frame_ms / 1000.0
        text_progress_delay_sec = (
            app_config.audio_stream_start_delay_sec
            + config.audio_delay_frames * frame_sec
        )
        visualization = VisualizationState(
            text_metadata=text_metadata,
            app_config=app_config,
            rate_window_sec=rate_window_sec,
            frame_sec=frame_sec,
            text_progress_delay_sec=text_progress_delay_sec,
            show_target=enable_speaking_rate,
        )

        def stage_update(status: str):
            """The page while a step before the first frame runs."""
            return (
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                render_audio_stream(
                    app_config, session_id=stream_session_id, status=status
                ),
                *generation_button_updates(
                    running=True,
                    paused=shared_generation_state.is_paused(control_session_id),
                ),
                control_session_id,
            )

        def with_stage_updates(stages):
            """Yields a page update per stage of `stages`, returns its result."""
            while True:
                try:
                    stage = next(stages)
                except StopIteration as done:
                    return done.value
                yield stage_update(STAGE_STATUS[stage])

        # The steps before the first frame, each shown as it starts: the prompt's
        # Mimi codes and speaker embedding (or the cache entry holding them), the
        # phonemes of the text, then the generation. On a CPU the prompt alone takes
        # longer than the first frame, which a listener would otherwise take for a
        # slow start.
        encode_options = dict(
            enhance_prompt=prompt_enhancement,
            apply_vad=voice_activity_detection,
            normalize_loudness=config.normalize_prompt_loudness,
        )
        prompt_encoding = (
            prompt_cache.load(prompt_audio_path, cache_name, **encode_options)
            if prompt_cache
            else None
        )
        if prompt_encoding is None:
            reporter = StageReporter()
            prompt_encoding = yield from with_stage_updates(
                reporter.run(
                    lambda: speech_generator.encode_prompt(
                        Path(prompt_audio_path), on_stage=reporter, **encode_options
                    )
                )
            )
            if prompt_cache:
                try:
                    prompt_cache.save(
                        prompt_audio_path,
                        *prompt_encoding,
                        name=cache_name,
                        **encode_options,
                    )
                except OSError as exc:
                    speech_generator.logger.warning(
                        f"could not write the prompt cache entry: {exc}"
                    )
        else:
            yield stage_update(CACHED_PROMPT_STATUS)

        reporter = StageReporter()
        stream = speech_generator.generate_stream(
            prompt_audio_path=Path(prompt_audio_path),
            text=text_generator(target_text) if streaming_input else target_text,
            speaking_rate=speaking_rate_gen,
            enhance_prompt=prompt_enhancement,
            apply_vad=voice_activity_detection,
            return_progress=True,
            max_stream_lead_sec=app_config.max_stream_lead_sec,
            prompt_encoding=prompt_encoding,
            on_stage=reporter,
            language=language,
        )
        stream_iter = iter(stream)
        first = yield from with_stage_updates(
            reporter.run(lambda: next(stream_iter, None))
        )
        stream_items = chain([first], stream_iter) if first is not None else iter(())

        buffer = []
        buffer_len = 0
        total_buffer = []
        stopped = False
        sent_text = None
        # The page keeps only the latest update and drops the ones it did not get
        # to render, so it is updated no more often than `min_stream_update_sec`:
        # frames that come sooner are merged into the next chunk, which hands the
        # player the same audio in fewer updates
        min_update_sec = app_config.min_stream_update_sec
        last_update = None

        def wait_for_update_slot():
            if last_update is not None:
                wait = last_update + min_update_sec - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            return time.perf_counter()

        while True:
            if not shared_generation_state.wait_if_paused(control_session_id):
                stopped = True
                break
            try:
                frame, _, progress = next(stream_items)
            except StopIteration:
                break
            if shared_generation_state.is_stopped(control_session_id):
                stopped = True
                break

            buffer.append(frame)
            total_buffer.append(frame)
            buffer_len += frame.shape[0]
            plot_update, _ = visualization.update(progress)

            if buffer_len >= chunk_size:
                if shared_generation_state.is_stopped(control_session_id):
                    stopped = True
                    break
                now = time.perf_counter()
                if last_update is not None and now - last_update < min_update_sec:
                    continue  # held for the next frame
                last_update = now
                audio = np.concatenate(buffer)
                stream_seq += 1
                # The text is re-rendered on whichever frame crosses a
                # `visual_update_sec` mark and a chunk spans several frames, so the
                # latest render is sent whenever it changed rather than the update
                # of the chunk's last frame (which would be a no-op most of the time)
                text_update = gr.update()
                if visualization.latest_text != sent_text:
                    sent_text = text_update = visualization.latest_text
                yield (
                    gr.update(),
                    gr.update(),
                    plot_update,
                    text_update,
                    render_audio_stream(
                        app_config,
                        session_id=stream_session_id,
                        seq=stream_seq,
                        sample_rate=config.mimi_sr,
                        audio=float32_to_int16(audio),
                        active=True,
                    ),
                    *generation_button_updates(
                        running=True,
                        paused=shared_generation_state.is_paused(control_session_id),
                    ),
                    control_session_id,
                )

                buffer = []
                buffer_len = 0

        stopped = stopped or shared_generation_state.is_stopped(control_session_id)
        if stopped and hasattr(stream, "close"):
            stream.close()
        final_text = visualization.final_text()

        if buffer_len > 0 and not stopped:
            final = np.concatenate(buffer)
            nfade = min(int(config.mimi_sr * app_config.fade_out_sec), final.shape[0])
            if nfade > 0:
                fade = np.linspace(1.0, 0.0, nfade, dtype=np.float32)
                final[-nfade:] *= fade
            stream_seq += 1
            last_update = wait_for_update_slot()
            yield (
                gr.update(),
                gr.update(),
                visualization.latest_plot,
                visualization.latest_text,
                render_audio_stream(
                    app_config,
                    session_id=stream_session_id,
                    seq=stream_seq,
                    sample_rate=config.mimi_sr,
                    audio=float32_to_int16(final),
                    active=True,
                ),
                *generation_button_updates(
                    running=True,
                    paused=shared_generation_state.is_paused(control_session_id),
                ),
                control_session_id,
            )

        if len(total_buffer) > 0:
            full_audio = np.concatenate(total_buffer)
            nfade = min(
                int(config.mimi_sr * app_config.fade_out_sec), full_audio.shape[0]
            )
            if nfade > 0:
                fade = np.linspace(1.0, 0.0, nfade, dtype=np.float32)
                full_audio[-nfade:] *= fade

            file_path = os.path.join(
                tempfile.gettempdir(), f"voxtream_{uuid.uuid4().hex}.wav"
            )
            sf.write(file_path, float32_to_int16(full_audio), config.mimi_sr)

            speaking_rate_state.stop()
            generation_control.finish()
            shared_generation_state.finish(control_session_id)
            wait_for_update_slot()
            yield (
                gr.update(value=file_path, visible=True),
                gr.update(interactive=True),
                visualization.latest_plot,
                final_text,
                render_audio_stream(
                    app_config,
                    session_id=stream_session_id,
                    seq=stream_seq + 1,
                    sample_rate=config.mimi_sr,
                    active=False,
                    final=True,
                ),
                *generation_button_updates(running=False),
                control_session_id,
            )
        else:
            speaking_rate_state.stop()
            generation_control.finish()
            shared_generation_state.finish(control_session_id)
            wait_for_update_slot()
            yield (
                gr.update(value=None, visible=False),
                gr.update(interactive=True),
                visualization.latest_plot,
                final_text,
                render_audio_stream(
                    app_config,
                    session_id=stream_session_id,
                    seq=stream_seq + 1,
                    sample_rate=config.mimi_sr,
                    active=False,
                    final=True,
                ),
                *generation_button_updates(running=False),
                control_session_id,
            )

    return run_generation


# ---------------------------------------------------------------------------
# the command line, the generator, the prompt cache
# ---------------------------------------------------------------------------


def add_common_args(
    parser: argparse.ArgumentParser, default_config: str, cache_help: str
) -> argparse.ArgumentParser:
    """The arguments of both demos; `cache_help` says what --build-prompt-cache
    encodes."""
    parser.add_argument(
        "-c",
        "--config",
        type=existing_file,
        help="Path to the config file",
        default=default_config,
    )
    parser.add_argument(
        "--app-config",
        type=existing_file,
        help="Path to the app config file",
        default="configs/app.json",
    )
    parser.add_argument(
        "--spk-rate-config",
        type=existing_file,
        help="Path to the speaking rate config file",
        default="configs/speaking_rate.json",
    )
    parser.add_argument(
        "--prompt-cache-dir",
        type=str,
        default="assets/prompt_cache",
        help="Directory of encoded prompts (Mimi codes and speaker embedding, see "
        "--build-prompt-cache); a prompt found there starts generating at once, one "
        "that is not is encoded and written there. Empty disables the cache",
    )
    parser.add_argument(
        "--build-prompt-cache",
        action="store_true",
        help=f"Encode {cache_help} into --prompt-cache-dir with the options the page "
        "opens with, then exit",
    )
    return parser


def load_generator(args) -> SpeechGenerator:
    with open(args.config) as f:
        config = SpeechGeneratorConfig(**json.load(f))
    with open(args.spk_rate_config) as f:
        spk_rate_config = json.load(f)
    # the backend (`gguf`, `gguf_dir`) and the CPU threads come from the config
    return SpeechGenerator(config, spk_rate_config)


def require_model(speech_generator: SpeechGenerator, multilingual: bool) -> None:
    """Exit with a pointer to the other demo when the model is not of this one's
    kind: a model with `languages` is VoXtream3's, one without is VoXtream2's."""
    has_languages = bool(speech_generator.languages)
    if has_languages == multilingual:
        return
    model = speech_generator.config.model_repo
    if has_languages:
        raise SystemExit(
            f"{model} is a multilingual model (VoXtream3): run its demo with "
            f"`{MULTILINGUAL_APP} -c <config>`; this demo is for VoXtream2, 2.1 and 2.5"
        )
    raise SystemExit(
        f"{model} is a model of English alone (VoXtream2, 2.1 or 2.5): run its demo "
        f"with `{ENGLISH_APP} -c <config>`; this demo is for VoXtream3"
    )


def on_cpu(speech_generator: SpeechGenerator) -> bool:
    return bool(speech_generator.gguf) or speech_generator.ctx.device == "cpu"


def require_fast_backend(speech_generator: SpeechGenerator) -> None:
    """
    Exit when the page would run on the CPU without llama.cpp. On the CPU only the
    GGUF (q8_0) stacks stream in real time, and only VoXtream2.5 and VoXtream3 have
    them: VoXtream2 and 2.1 in PyTorch on the CPU are too slow for a demo.
    """
    if speech_generator.gguf or speech_generator.ctx.device != "cpu":
        return
    model = speech_generator.config.model_repo
    if speech_generator.config.gguf:
        raise SystemExit(
            f"No GPU, and llama-cpp-python is not installed: {model} would run in "
            "PyTorch on the CPU, which is too slow for the demo. Install "
            "llama-cpp-python or run on a GPU"
        )
    raise SystemExit(
        f"No GPU, and {model} has no GGUF weights (config `gguf` is off): the CPU "
        "demo runs VoXtream2.5 and VoXtream3 only; VoXtream2 and 2.1 need a GPU"
    )


def prompt_enhancement_available(speech_generator: SpeechGenerator) -> bool:
    """Enhancing the prompt takes a GPU: a page on the CPU does without."""
    return not on_cpu(speech_generator)


def describe_backend(speech_generator: SpeechGenerator) -> str:
    if speech_generator.gguf:
        source = speech_generator.gguf["dir"] or speech_generator.config.model_repo
        return f"llama.cpp q8_0 from {source}"
    return f"PyTorch on {speech_generator.ctx.device}"


def open_prompt_cache(args, config: SpeechGeneratorConfig) -> Optional[PromptCache]:
    """The cache of `--prompt-cache-dir`; None when it is empty."""
    if not args.prompt_cache_dir:
        return None
    cache = PromptCache(args.prompt_cache_dir, config)
    print(f"Prompt cache: {len(cache.entries())} entries in {cache.directory}")
    return cache


def encode_prompts(
    speech_generator: SpeechGenerator,
    cache: PromptCache,
    prompts: Iterable[Tuple[str, Optional[str]]],
) -> None:
    """
    Encode each `(audio path, name in the cache)` with the options the page opens
    with, unless it is in the cache. A prompt the page hands over as an upload
    reaches the generator as the copy gradio makes of it, which keeps the samples of
    16-bit PCM alone.
    """
    options = dict(
        enhance_prompt=PROMPT_ENHANCEMENT_DEFAULT,
        apply_vad=VOICE_ACTIVITY_DETECTION_DEFAULT,
        normalize_loudness=speech_generator.config.normalize_prompt_loudness,
    )
    for audio_path, name in prompts:
        if cache.load(audio_path, name, **options) is not None:
            print(f"{audio_path}: in the cache")
            continue
        path = cache.save(
            audio_path,
            *speech_generator.encode_prompt(Path(audio_path), **options),
            name=name,
            **options,
        )
        print(f"{audio_path} -> {path}")
    print(f"{len(cache.entries())} entries in {cache.directory}")


def load_examples(path: str | Path) -> List[list]:
    """The rows (prompt audio, text) of an examples file (`{"examples": [...]}`); a
    prompt path of the repository is found as `voxtream.resources` finds it."""
    with open(path) as f:
        examples = json.load(f).get("examples", [])
    return [[str(find_file(row[0])), *row[1:]] for row in examples]


def own_gradio_temp_dir() -> None:
    """
    gradio copies the files of a page (the prompts of the examples, uploads) into
    `gradio` of the temporary directory. On a shared machine that folder may be
    another user's, and the page then fails as it is built: a folder of this user is
    used instead (`GRADIO_TEMP_DIR`, which is left alone when it is set).
    """
    if os.environ.get("GRADIO_TEMP_DIR"):
        return
    shared = Path(tempfile.gettempdir()) / "gradio"
    if shared.exists() and not os.access(shared, os.W_OK | os.X_OK):
        own = Path(tempfile.gettempdir()) / f"gradio-{getpass.getuser()}"
        own.mkdir(mode=0o700, exist_ok=True)
        os.environ["GRADIO_TEMP_DIR"] = str(own)
        print(f"{shared} is not writable: gradio files go to {own}")
