# main.py
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import FileResponse
import os, shutil, uuid, datetime, tempfile
import torch
from faster_whisper import WhisperModel
from langchain_community.llms import Ollama
from gtts import gTTS

app = FastAPI()

# --- Allow CORS for frontend communication ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Whisper + LLM Setup ---
whisper_model = WhisperModel("base.en", compute_type="int8", device="cuda" if torch.cuda.is_available() else "cpu")
llm = Ollama(model="llama3")

# --- Directory Setup ---
LOG_DIR = "logs"
AUDIO_DIR = "audio"
CHUNK_DIR = "temp_chunks"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(CHUNK_DIR, exist_ok=True)

# --- Request Schema ---
class Query(BaseModel):
    text: str

# --- Logging Functions ---
def log_conversation(user_input, system_output):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(LOG_DIR, "conversation_log.txt"), "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] USER: {user_input}\n")
        f.write(f"[{timestamp}] AI: {system_output}\n\n")

def log_error(error_msg):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(LOG_DIR, "error_log.txt"), "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] ERROR: {error_msg}\n")

# --- Full Audio Transcription ---
@app.post("/transcribe/")
async def transcribe(file: UploadFile = File(...)):
    try:
        temp_path = f"temp_{uuid.uuid4()}.wav"
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        segments, _ = whisper_model.transcribe(temp_path, vad_filter=True)
        text = " ".join([segment.text for segment in segments])
        os.remove(temp_path)
        return {"transcription": text}
    except Exception as e:
        log_error(str(e))
        return {"error": str(e)}

# --- Real-time Chunk Transcription ---
@app.post("/transcribe-stream/")
async def transcribe_stream(file: UploadFile = File(...)):
    try:
        temp_path = os.path.join(CHUNK_DIR, f"{uuid.uuid4()}.wav")
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        segments, _ = whisper_model.transcribe(temp_path, vad_filter=True)
        text = " ".join([segment.text for segment in segments])
        os.remove(temp_path)
        return {"transcription": text}
    except Exception as e:
        log_error(str(e))
        return {"error": str(e)}

# --- AI Answer Generation ---
@app.post("/ask/")
async def ask_question(query: Query):
    try:
        response = llm.invoke(query.text)
        log_conversation(query.text, response)

        # Generate TTS audio
        tts = gTTS(text=response, lang='en')
        audio_filename = f"output_{uuid.uuid4().hex}.mp3"
        audio_path = os.path.join(AUDIO_DIR, audio_filename)
        tts.save(audio_path)

        return {
            "answer": response,
            "audio_file": audio_filename
        }
    except Exception as e:
        log_error(str(e))
        return {"error": str(e)}

# --- Audio File Endpoint ---
@app.get("/get-audio/{filename}")
async def get_audio(filename: str):
    audio_path = os.path.join(AUDIO_DIR, filename)
    return FileResponse(audio_path, media_type="audio/mpeg")
