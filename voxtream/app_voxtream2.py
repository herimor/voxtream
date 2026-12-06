"""
The gradio demo of VoXtream2, 2.1 and 2.5, the English models: a prompt audio
(upload or microphone) and a text, with examples. VoXtream3, the multilingual model,
has its own demo, `voxtream.app` (`voxtream-app`).
"""

import argparse
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import gradio as gr
import soundfile as sf

from voxtream.config import SpeechGeneratorConfig
from voxtream.utils.app import (
    CUSTOM_CSS,
    AppConfig,
    PromptCache,
    build_low_latency_audio_head,
    clear_outputs,
    load_app_config,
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
    load_examples,
    load_generator,
    open_prompt_cache,
    output_components,
    own_gradio_temp_dir,
    prompt_enhancement_available,
    require_fast_backend,
    require_model,
    wire_generation_controls,
)
from voxtream.utils.generator import existing_file


def demo_app(
    config: SpeechGeneratorConfig,
    app_config: AppConfig,
    demo_examples,
    synthesize_fn,
    controls: DemoControls,
    prompt_enhancement_visible: bool = True,
) -> gr.Blocks:
    """
    Args:
        demo_examples: rows of prompt audio and text
        synthesize_fn: `build_generation_runner`
        controls: the state behind the page's controls
        prompt_enhancement_visible: offer the enhancement of the prompt (on a GPU)
    """
    with gr.Blocks(
        css=CUSTOM_CSS,
        head=build_low_latency_audio_head(app_config),
        title="VoXtream2",
    ) as demo:
        gr.Markdown("# VoXtream2 TTS demo")

        with gr.Row(equal_height=True, elem_id="cols"):
            with gr.Column(scale=1, elem_id="left-col"):
                prompt_audio = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label=(
                        "Prompt audio (3-10 sec of target voice. "
                        f"Max {config.max_prompt_sec} sec)"
                    ),
                )
                options = advanced_options(prompt_enhancement_visible)

            with gr.Column(scale=1, elem_id="right-col"):
                target_text = gr.Textbox(
                    lines=4,
                    max_length=config.max_phone_tokens,
                    label=(
                        "Target text (Required, "
                        f"max {config.max_phone_tokens} chars)"
                    ),
                    placeholder="What you want the model to say",
                )
                output_audio, stream_audio = output_components(app_config)

        panel = generation_panel(app_config)
        wire_generation_controls(controls, options, panel)

        def validate_inputs(audio, ttext):
            if not audio:
                return gr.update(
                    visible=True, value="⚠️ Please provide a prompt audio."
                ), gr.update(interactive=False)
            if not ttext or not ttext.strip():
                return gr.update(
                    visible=True, value="⚠️ Please provide target text."
                ), gr.update(interactive=False)
            return gr.update(visible=False, value=""), gr.update(interactive=True)

        for inp in [prompt_audio, target_text]:
            inp.change(
                fn=validate_inputs,
                inputs=[prompt_audio, target_text],
                outputs=[panel.validation_msg, panel.submit_btn],
            )

        outputs = generation_outputs(output_audio, stream_audio, options, panel)
        generation_inputs = [
            prompt_audio,
            target_text,
            options.prompt_enhancement,
            options.voice_activity_detection,
            options.streaming_input,
            panel.speaking_rate_control,
            options.enable_speaking_rate,
        ]
        panel.submit_btn.click(
            fn=controls.prepare_generation,
            inputs=[panel.speaking_rate_control, options.enable_speaking_rate],
            outputs=outputs,
            show_progress="hidden",
        ).then(
            fn=synthesize_fn,
            inputs=[*generation_inputs, panel.generation_session],
            outputs=outputs,
            api_name="synthesize_fn",
        )

        panel.clear_btn.click(
            fn=controls.clear_generation,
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
            ],
        )

        gr.Markdown("### Examples")
        ex = gr.Examples(
            examples=demo_examples,
            inputs=generation_inputs,
            outputs=outputs,
            fn=synthesize_fn,
            cache_examples=False,
        )

        ex.dataset.click(
            fn=lambda: (*clear_outputs(app_config), ""),
            inputs=[],
            outputs=[
                output_audio,
                panel.rate_plot,
                panel.text_progress,
                stream_audio,
                panel.generation_session,
            ],
            queue=False,
        ).then(
            fn=validate_inputs,
            inputs=[prompt_audio, target_text],
            outputs=[panel.validation_msg, panel.submit_btn],
            queue=False,
        )

    return demo


def parse_args(argv=None):
    parser = add_common_args(
        argparse.ArgumentParser(description="The gradio demo of VoXtream2/2.1/2.5"),
        default_config="configs/generator_voxtream2.5.json",
        cache_help="the prompts of the examples",
    )
    parser.add_argument(
        "--examples-config",
        type=existing_file,
        help="Path to the examples config file",
        default="assets/examples.json",
    )
    return parser.parse_args(argv)


def build_prompt_cache(args) -> None:
    """Encode the prompt of every example into the cache."""
    speech_generator = load_generator(args)
    require_model(speech_generator, multilingual=False)
    cache = PromptCache(args.prompt_cache_dir, speech_generator.config)
    paths = list(
        dict.fromkeys(example[0] for example in load_examples(args.examples_config))
    )
    for audio_path in paths:
        if sf.info(audio_path).subtype != "PCM_16":
            print(
                f"{audio_path}: not 16-bit PCM, so the copy gradio makes of it will "
                "not match this entry"
            )
    encode_prompts(speech_generator, cache, [(path, None) for path in paths])


def build_demo(args) -> gr.Blocks:
    own_gradio_temp_dir()
    app_config = load_app_config(args.app_config)
    demo_examples = load_examples(args.examples_config)
    speech_generator = load_generator(args)
    require_model(speech_generator, multilingual=False)
    require_fast_backend(speech_generator)
    config = speech_generator.config
    print(f"Backend: {describe_backend(speech_generator)}")
    prompt_cache = open_prompt_cache(args, config)

    controls = DemoControls(app_config)
    synthesize_fn = build_generation_runner(
        config, app_config, speech_generator, controls, prompt_cache
    )
    return demo_app(
        config,
        app_config,
        demo_examples,
        synthesize_fn,
        controls,
        prompt_enhancement_visible=prompt_enhancement_available(speech_generator),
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
