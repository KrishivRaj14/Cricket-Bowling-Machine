from gpiozero import AngularServo
from time import sleep
import speech_recognition as sr

recognizer = sr.Recognizer()
servo = AngularServo(18, min_pulse_width=0.0005, max_pulse_width=0.0025)

# Load your WAV file
fileName = input("file name: ")
audio_file = fileName + ".wav"  # replace with your file name

with sr.AudioFile(audio_file) as source:
    print("Reading audio file...")
    audio_data = recognizer.record(source)

# Recognize (convert to text) using Google Web Speech API
try:
    text = recognizer.recognize_google(audio_data)
    print("Text from audio:")
    print(text)
except sr.UnknownValueError:
    print("Google Speech Recognition could not understand audio")
except sr.RequestError as e:
    print(f"Could not request results; {e}")

if(text == "right"):
    servo.angle = -90
    sleep(1)
    print("right done")
elif(text == "left"):
    servo.angle = 90
    sleep(1)
    print("left done")


servo.angle = 0
sleep(1)
print("streightened")
