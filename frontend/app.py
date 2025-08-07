# app.py
import streamlit as st
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import tempfile
import requests
import queue
import webrtcvad
import base64
import time
import wave
from pydub import AudioSegment
import threading

BACKEND_URL = "http://127.0.0.1:8000"  # Your FastAPI backend

st.set_page_config(page_title="Voice AI Assistant", layout="centered")
st.title("🎙️ Grok-Like Offline AI Assistant")
st.markdown("Speak into the mic. It auto-detects silence, shows **live transcription**, and responds with AI.")

# --- VAD Setup ---
vad = webrtcvad.Vad(2)
q_audio = queue.Queue()

# --- Chat History State ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Display Audio ---
def play_audio(audio_url):
    audio_bytes = requests.get(audio_url).content
    b64 = base64.b64encode(audio_bytes).decode()
    audio_html = f"""
        <audio autoplay controls>
            <source src="data:audio/wav;base64,{b64}" type="audio/wav">
        </audio>
    """
    st.markdown(audio_html, unsafe_allow_html=True)

# --- Get Duration for Delay ---
def get_audio_duration(audio_url):
    audio_bytes = requests.get(audio_url).content
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmpfile:
        tmpfile.write(audio_bytes)
        tmpfile.flush()
        audio = AudioSegment.from_mp3(tmpfile.name)
        return audio.duration_seconds

# --- Real-time VAD Recording with Transcription ---
def record_with_transcription():
    samplerate = 16000
    blocksize = 320
    silence_limit = 20  # ~2 seconds
    silence_counter = 0
    frames = []
    stream_text = st.empty()

    def callback(indata, frames_count, time_info, status):
        audio_chunk = indata[:, 0].tobytes()
        is_speech = vad.is_speech(audio_chunk, sample_rate=samplerate)
        q_audio.put((audio_chunk, is_speech))

    with sd.InputStream(samplerate=samplerate, channels=1, dtype='int16',
                        blocksize=blocksize, callback=callback):
        st.info("🎧 Listening... Start speaking.")
        while True:
            audio_chunk, is_speech = q_audio.get()
            frames.append(audio_chunk)
            if is_speech:
                silence_counter = 0
            else:
                silence_counter += 1

            # Send current frame for partial transcription (non-blocking)
            if len(frames) % 10 == 0:
                temp_audio = b''.join(frames)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmpfile:
                    wav.write(tmpfile.name, samplerate, np.frombuffer(temp_audio, dtype=np.int16))
                    with open(tmpfile.name, "rb") as f:
                        try:
                            r = requests.post(f"{BACKEND_URL}/transcribe/", files={"file": f})
                            if r.status_code == 200:
                                partial = r.json().get("transcription", "")
                                if partial.strip():
                                    stream_text.markdown(f"**🧑 You (live):** {partial}")
                        except:
                            pass

            if silence_counter > silence_limit:
                break
        st.success("✅ Recording complete.")
    return b''.join(frames)

# --- Main Conversation Loop ---
def auto_voice_chat():
    st.session_state.chat_history = []

    while True:
        # USER SPEAKS
        st.info("🎤 Your turn to speak...")
        audio_data = record_with_transcription()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmpfile:
            wav.write(tmpfile.name, 16000, np.frombuffer(audio_data, dtype=np.int16))
            with open(tmpfile.name, "rb") as f:
                st.info("🧠 Transcribing your message...")
                r = requests.post(f"{BACKEND_URL}/transcribe/", files={"file": f})

        if r.status_code != 200:
            st.error("❌ Transcription failed.")
            break

        transcription = r.json().get("transcription", "")
        if not transcription.strip():
            st.warning("⚠️ No clear speech detected.")
            break

        st.session_state.chat_history.append({"role": "user", "text": transcription})

        # AI RESPONDS
        st.info("🤖 AI is thinking...")
        response = requests.post(f"{BACKEND_URL}/ask/", json={"text": transcription})
        if response.status_code != 200:
            st.error("❌ AI failed to generate a response.")
            break

        result = response.json()
        answer = result.get("answer", "")
        audio_filename = result.get("audio_file", "")
        st.session_state.chat_history.append({"role": "ai", "text": answer})

        # DISPLAY CHAT
        st.markdown("---")
        for msg in st.session_state.chat_history:
            role = "🧑 You" if msg["role"] == "user" else "🤖 AI"
            st.markdown(f"**{role}:** {msg['text']}")

        # PLAY AI RESPONSE
        if audio_filename:
            audio_url = f"{BACKEND_URL}/get-audio/{audio_filename}"
            play_audio(audio_url)
            time.sleep(get_audio_duration(audio_url) + 1)
            time.sleep(5)  # <-- Wait 5 seconds before next listening

# --- Start Button ---
if st.button("🎤 Start Live Voice Chat"):
    auto_voice_chat()
