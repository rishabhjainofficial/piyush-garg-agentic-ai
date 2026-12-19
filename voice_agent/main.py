from dotenv import load_dotenv
import subprocess
import speech_recognition as sr
from groq import Groq

load_dotenv()

client = Groq()


def play_audio_bytes(audio_bytes: bytes) -> None:
    """Play audio bytes of any format supported by ffplay directly from memory."""
    subprocess.run(
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", "-i", "pipe:0"],
        input=audio_bytes,
        check=True,
    )

def main():
    r = sr.Recognizer()

    with sr.Microphone() as source:
        r.adjust_for_ambient_noise(source)
        r.pause_threshold = 2
        SYSTEM_PROMPT = """
                You are a expert voice agent. You are given the transcript of what user has said using voice. 
                You need to output as if you are an voice agent and whatever you speak will be converted back to audio using AI and payload back to user.
            """
        messages = [{"role": "system","content": SYSTEM_PROMPT}]
        
        while True:
            print("Say something...")

            audio = r.listen(source)

            print("Processing audio ... (STT)")

            query = r.recognize_google(audio, language="en-in")
            print(f"You said: {query}")
            messages.append({"role": "user", "content": query})
            response = client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=messages
            )
            llm_output = response.choices[0].message.content
            messages.append({"role": "assistant", "content": llm_output})
            print(f"AI said: {llm_output}")

            speech_response = client.audio.speech.create(
                model="canopylabs/orpheus-v1-english",
                voice="troy",
                input=llm_output,
                response_format="wav"
            )
            play_audio_bytes(speech_response.read())

main()