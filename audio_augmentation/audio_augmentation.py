import librosa
import numpy as np
import soundfile as sf

# Load original audio
def load_audio(file_path):
    audio, sample_rate = librosa.load(file_path, sr=None)
    return audio, sample_rate


# Noise Addition
def add_noise(audio):
    noise = np.random.normal(0, 0.02, len(audio))
    return audio + noise
# Time Stretching
def time_stretch(audio):
    return librosa.effects.time_stretch(audio, rate=0.8)
# Pitch Shifting
def pitch_shift(audio, sample_rate):
    return librosa.effects.pitch_shift(
        y=audio,
        sr=sample_rate,
        n_steps=2
    )



# Save augmented audio
def save_audio(audio, sample_rate, output_path):
    audio = np.clip(audio, -1.0, 1.0)
    sf.write(output_path, audio, sample_rate)


# Main execution
audio, sample_rate = load_audio("dataset/original (1).wav.wav")

noisy_audio = add_noise(audio)

save_audio(
    noisy_audio,
    sample_rate,
    "augmented_audio/noise_added.wav"
)

print("Noise augmentation completed successfully!")
# Apply time stretching
stretched_audio = time_stretch(audio)
save_audio(stretched_audio, sample_rate, "augmented_audio/time_stretched.wav")

print("Time stretching completed successfully!")
# Apply pitch shifting
shifted_audio = pitch_shift(audio, sample_rate)
save_audio(shifted_audio, sample_rate, "augmented_audio/pitch_shifted.wav")

print("Pitch shifting completed successfully!")
