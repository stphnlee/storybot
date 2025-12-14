import sounddevice as sd
from scipy.io.wavfile import write
import subprocess
import requests
import json
import threading
import queue

SAMPLE_RATE = 16000

SYSTEM_PROMPT = """
You are the Storyteller, talking with a young child via voice.

Rules:
- You ONLY speak as the Storyteller.
- NEVER write lines starting with "Child:" or "Storyteller:".
- NEVER write a script or both sides of a conversation.
- NEVER invent what the child says.
- Reply in at most 2–3 short sentences.
- Sound positive, encouraging, and age-appropriate.
- At the end of every reply, always ask the child what should happen next
  or if they want to change something.
- Output MUST be only what the Storyteller says, as plain text, with no speaker labels.
"""

def record_audio():
    print("Recording... speak now")
    audio = sd.rec(int(5 * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    write("input.wav", SAMPLE_RATE, audio)
    print("Done recording")

def transcribe():
    result = subprocess.check_output([
        "../whisper.cpp/build/bin/whisper-cli",
        "-m", "../whisper.cpp/models/ggml-base.en.bin",
        "-f", "input.wav",
        "-nt"
    ]).decode()
    return result.strip()

def ask_llm(prompt):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "phi3",
            "prompt": f"You are a kind storyteller for a child.\n{prompt}",
            "stream": False
        }
    )
    return r.json()["response"]

def ask_llm_stream(prompt):
    with requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "phi3",
            "prompt": prompt,
            "stream": True,
        },
        stream=True,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            # Ollama sends one JSON object per line with partial text in "response"
            chunk = data.get("response", "")
            if chunk:
                yield chunk

def speak(text):
    result = subprocess.run(
        ["/usr/bin/piper-tts",
         "--model", "/home/stphnlee/piper-voices/en_US-amy-medium.onnx",
         "--length_scale", "0.8",  # < 1.0 = faster, > 1.0 = slower
         "--output_file", "out.wav"],
        input=text.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        print("piper-tts failed:")
        print(result.stderr.decode())
        return

    subprocess.run(["aplay", "out.wav"])

if __name__ == "__main__":
    conversation_history = ""

    # --- TTS worker setup ---
    tts_queue = queue.Queue()

    def tts_worker():
        while True:
            text = tts_queue.get()
            if text is None:  # sentinel to shut down
                tts_queue.task_done()
                break
            speak(text)
            tts_queue.task_done()

    worker = threading.Thread(target=tts_worker, daemon=True)
    worker.start()
    # --- end TTS worker setup ---

    try:
        while True:
            print(
                "\nPress ENTER to talk (speech), "
                "or type your message, or type 'q' then ENTER to quit."
            )
            user_input = input(">> ")

            # quit?
            if user_input.strip().lower() == "q":
                break

            # If user just pressed ENTER, record from mic
            if user_input.strip() == "":
                # Wait for any queued speech to finish playing before recording
                tts_queue.join()
                record_audio()
                text = transcribe()
            else:
                # Use typed text directly
                text = user_input.strip()

            print("You said:", text)

            # Build conversational prompt with history
            prompt = (
                f"{SYSTEM_PROMPT}\n\n"
                "Previous conversation (for context only; do NOT imitate the"
                " formatting or speaker labels below):\n"
                f"{conversation_history}\n\n"
                f'The child has just said: "{text}"\n\n'
                "Now produce ONLY the Storyteller's next reply as plain text.\n"
                "- Do NOT write 'Child:' or 'Storyteller:'.\n"
                "- Do NOT write a script or multiple speakers.\n"
                "Storyteller's reply:"
            )

            buffer = ""
            full_response = ""

            for chunk in ask_llm_stream(prompt):
                print(chunk, end="", flush=True)
                buffer += chunk
                full_response += chunk

                # when we reach a sentence end, send it to TTS (async)
                if any(p in buffer for p in [".", "!", "?"]) and len(buffer) > 40:
                    part, buffer = buffer, ""
                    tts_queue.put(part)

            if buffer.strip():
                tts_queue.put(buffer)

            # Update history so the model can keep context
            conversation_history += f"\nChild: {text}\nStoryteller: {full_response.strip()}"
    finally:
        # tell worker to stop and wait for it
        tts_queue.put(None)
        worker.join()
