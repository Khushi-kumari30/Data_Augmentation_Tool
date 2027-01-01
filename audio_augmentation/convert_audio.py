from pydub import AudioSegment

audio = AudioSegment.from_file("dataset/original.mp4")

audio.export("dataset/original.wav", format="wav")

print("Conversion successful!")