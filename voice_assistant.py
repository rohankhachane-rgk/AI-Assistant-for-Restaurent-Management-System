import speech_recognition as sr
import pyttsx3

engine = pyttsx3.init()
engine.setProperty("rate", 165)
engine.setProperty("volume", 1.0)

is_speaking = False


def stop_speaking():
    global is_speaking

    try:
        engine.stop()
    except Exception as e:
        print("Stop voice error:", e)

    is_speaking = False


def speak(text):
    global is_speaking

    try:
        stop_speaking()
        is_speaking = True
        engine.say(text)
        engine.runAndWait()
        is_speaking = False

    except Exception as e:
        print("Voice speak error:", e)
        is_speaking = False


def listen():
    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            print("Listening...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)

        query = recognizer.recognize_google(audio)
        print("You said:", query)
        return query

    except Exception as e:
        print("Voice listen error:", e)
        return None
