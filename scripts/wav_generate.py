#!/usr/bin/env python

import os
from gtts import gTTS
from pydub import AudioSegment

def generate_wav_files():
    # Define the output directory
    output_dir = "../tests/alexa_test_audio"
    os.makedirs(output_dir, exist_ok=True)

    # Define the text for the 3 specific cases
    test_cases = {
        "1_no_keyword.wav": "The weather is absolutely beautiful today and the sky is completely clear.",
        "2_keyword_once.wav": "Alexa, what is the weather forecast for today?",
        "3_keyword_multiple.wav": "Alexa, turn on the living room lights. Alexa, play my favorite playlist. Alexa, set a timer for ten minutes."
    }

    print("Generating WAV files... (This may take a few moments)")

    for filename, text in test_cases.items():
        mp3_path = os.path.join(output_dir, filename.replace('.wav', '.temp.mp3'))
        wav_path = os.path.join(output_dir, filename)

        # 1. Generate speech using Google TTS (saves as MP3 temporarily)
        tts = gTTS(text=text, lang='en', tld='com')
        tts.save(mp3_path)

        # 2. Convert the MP3 to a standard WAV file (16kHz, 16-bit, Mono is standard for wake-word testing)
        sound = AudioSegment.from_mp3(mp3_path)

        # Optional: Convert to mono and 16kHz if your wake-word engine requires it
        # sound = sound.set_channels(1).set_frame_rate(16000)

        sound.export(wav_path, format="wav")

        # 3. Clean up the temporary MP3 file
        os.remove(mp3_path)
        print(f"Successfully generated: {wav_path}")

    print("\nAll files generated successfully in the './alexa_test_audio' directory!")

if __name__ == "__main__":
    generate_wav_files()
