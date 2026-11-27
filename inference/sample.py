"""Synthesize speech with a released FastPitch and HiFi-GAN checkpoint pair."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def synthesize(checkpoints, lang, text, speaker, output, use_cuda, pcm16, raw, pitch_semitones=0.0):
    import soundfile as sf
    from TTS.utils.synthesizer import Synthesizer

    model_dir = checkpoints / lang
    acoustic = model_dir / "fastpitch"
    vocoder = model_dir / "hifigan"
    speakers = str((acoustic / "speakers.pth").resolve())
    with (acoustic / "config.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    # Released configs may refer to the speaker map on the training machine.
    config["speakers_file"] = speakers
    config["model_args"]["speakers_file"] = speakers
    with TemporaryDirectory() as tmp:
        local_config = Path(tmp) / "config.json"
        local_config.write_text(json.dumps(config), encoding="utf-8")
        model = Synthesizer(
            tts_checkpoint=str(acoustic / "best_model.pth"),
            tts_config_path=str(local_config),
            tts_speakers_file=speakers,
            vocoder_checkpoint=str(vocoder / "best_model.pth"),
            vocoder_config=str(vocoder / "config.json"),
            use_cuda=use_cuda,
        )
        if raw:
            audio = model.tts(text, speaker_name=speaker)
            rate = model.output_sample_rate
        else:
            from src.inference import TextToSpeechEngine

            engine = TextToSpeechEngine({lang: model})
            audio = engine.infer_from_text(input_text=text, lang=lang, speaker_name=speaker)
            rate = engine.target_sr
        if pitch_semitones:
            import librosa
            import numpy as np

            audio = librosa.effects.pitch_shift(np.asarray(audio, dtype=np.float32), sr=rate, n_steps=pitch_semitones)
        sf.write(output, audio, rate, format="WAV", subtype="PCM_16" if pcm16 else "FLOAT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--lang")
    parser.add_argument("--text")
    parser.add_argument("--speaker", default="male")
    parser.add_argument("--output", type=Path, default=Path("speech.wav"))
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--pcm16", action="store_true")
    parser.add_argument("--raw", action="store_true", help="Skip text normalization and audio postprocessing")
    parser.add_argument("--pitch-semitones", type=float, default=0.0, help="Shift output pitch while preserving duration")
    args = parser.parse_args()
    if (args.lang is None) != (args.text is None):
        parser.error("--lang and --text must be supplied together")
    examples = [(args.lang, args.text, args.speaker, args.output)] if args.lang else [
        ("hi", "सलाम दुनिया", "male", "hindi_audio.wav"),
        ("ta", "வணக்கம் உலகம்", "female", "tamil_audio.wav"),
    ]
    for lang, text, speaker, output in examples:
        synthesize(args.checkpoints, lang, text, speaker, output, args.cuda, args.pcm16, args.raw, args.pitch_semitones)


if __name__ == "__main__":
    main()
