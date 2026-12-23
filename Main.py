import os
import subprocess
import sys
import urllib.request
import zipfile

packages = [
    "numpy",
    "sherpa-onnx",
    "faster-whisper",
    "soundfile",
    "sounddevice",
]

subprocess.run(
    [sys.executable, "-m", "pip", "install", *packages],
    check=True
)

import numpy as np
import sherpa_onnx
import soundfile as sf
import sounddevice as sd

from faster_whisper import WhisperModel
from difflib import SequenceMatcher

model_urls = {
    "dpdfnet": "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_dpdfnet-a0f2.zip",
    "whisper-base-int8": "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_whisper-base-int8-c7f5.zip"

}

os.makedirs("models",exist_ok=True)

def download_model(name):
    folder = "models/" + name
    if not os.path.exists(folder):
        print("Downloading", name, "...")
        file, _ = urllib.request.urlretrieve(model_urls[name])
        with zipfile.ZipFile(file, "r") as model_zip:
            model_zip.extractall("models")
    return folder

denoiser_folder = download_model("dpdfnet")
whisper_folder = download_model("whisper-base-int8")

print ("\nLoading AI models.....")
denoiser_config = sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(
model=denoiser_folder + "/dpdfnet2.onnx",
attenuation_limit_db=12.0
)

denoiser = sherpa_onnx.OfflineSpeechDenoiser(
    sherpa_onnx.OfflineSpeechDenoiserConfig(
        model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            dpdfnet=denoiser_config
        )
    )
)

whisper = WhisperModel(
    whisper_folder,
    device="cpu",
    compute_type="int8"
)

print("AI models loaded successfully!")
RATE = 16000
SECONDS = 20


target = "My Favorite planet is saturn because of its beatiful rings."

print("\nNOISE-CANCELLING MIC")
print("Turn on a fan or play some background noise.")
print("\nRead this sentence aloud:")
print(target)

input("\nPress Enter to start recording...")

recording = sd.rec(
    SECONDS * RATE,
    samplerate=RATE,
    channels=1,
    dtype="float32"
)

sd.wait()

noisy_audio = recording.flatten()
print("Recording completed!")

print("\nRemoving background noise...")
result = denoiser.run(noisy_audio, RATE)
clean_audio = np.array(result.samples, dtype=np.float32)
print("Noise cancellation completed!")

def transcribe(audio):
    segments, info = whisper.transcribe(
        audio,
        language="en",
        beam_size=1
    )

    text = ""
    for segment in segments:
        text += segment.text

    return text.strip()

print("\nChecking original recording..")
before_text=transcribe(noisy_audio)

print("checking cleaned recording..")
after_text = transcribe(clean_audio)

def similarity(text1, text2):
    words1 = text1.lower().replace(".", "").replace(",", "").split()
    words2 = text2.lower().replace(".", "").replace(",", "").split()

    score = SequenceMatcher(None, words1, words2).ratio()
    return round(score * 100)

before_score = similarity(target, before_text)
after_score = similarity(target, after_text)

print("\n============ RESULTS ============")

print("\nExpected sentence:")
print(target)

print("\nBefore noise cancellation:")
print(before_text)

print("Similarity:", before_score, "%")

print("\nAfter noise cancellation:")
print(after_text)

print("Similarity:", after_score, "%")

if after_score > before_score:
    print("\nAI successfully improved speech recognition!")
elif after_score == before_score:
    print("\nNo Improvement detected. Try recording again.")
else:
    print("\nNoise cancellation did not improve recognition.")

sf.write("before.wav", noisy_audio, RATE)
sf.write("after.wav", clean_audio, RATE)

print("\nAudio recordings saved successfully!")
input("\nPress Enter to fear the original recording...")

sd.play(noisy_audio, RATE)
sd.wait()

input("\nPress enter to hear the cleaned recording...")

sd.play(clean_audio, RATE)
sd.wait()

print("\nProject completed!")