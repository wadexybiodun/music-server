from fastapi import FastAPI, UploadFile, File
import librosa
import numpy as np
import shutil

app = FastAPI()

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):

    temp_file = "temp.wav"

    with open(temp_file, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    y, sr = librosa.load(temp_file)

    # Basic pitch detection (starter)
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)

    notes = []
    for t in range(pitches.shape[1]):
        index = magnitudes[:, t].argmax()
        pitch = pitches[index, t]
        if pitch > 0:
            notes.append(round(pitch,2))

    return {
        "detected_pitch_samples": notes[:20],
        "message": "Analysis working!"
    }