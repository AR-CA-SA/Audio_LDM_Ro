import matplotlib.pyplot as plt
import librosa.display

import numpy as np

audio_file = "techno.wav"

y ,sr = librosa.load(audio_file)

S = librosa.feature.melspectrogram(y=y,sr=sr)

plt.figure(figsize=(10,4))
librosa.display.specshow(librosa.power_to_db(S, ref=np.max),sr=sr,x_axis='time', y_axis='mel')
plt.colorbar(format = "%+2.0f dB")
plt.show()
