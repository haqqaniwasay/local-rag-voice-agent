# mic_test.py
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav

duration = 5  # seconds
sample_rate = 16000

print("🎙️ Recording... Speak into the mic")
audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='int16')
sd.wait()
print("✅ Recording complete. Saving to mic_test.wav")

wav.write("mic_test.wav", sample_rate, audio)
