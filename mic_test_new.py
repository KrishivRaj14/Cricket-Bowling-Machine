import speech_recognition as sr
import sounddevice
from gpiozero import AngularServo
from time import sleep

# Initialize recognizer
rec = sr.Recognizer()
rec.energy_threshold = 400
servo = AngularServo(18, min_pulse_width=0.0005, max_pulse_width=0.0025)

def recognize_speech():
    with sr.Microphone() as source:
        rec.adjust_for_ambient_noise(source, duration=1)
        print("Listening...")
        try:
            # No timeout -> waits indefinitely for you to start speaking
            audio = rec.listen(source)
        except sr.WaitTimeoutError:
            # Safety net in case a timeout ever fires; just loop again
            return

    try:
        text = rec.recognize_google(audio, language="en-EN")
        print(f"You said: {text}")

        if text == "right":
            servo.angle = -90
            sleep(0.25)
            print("motor to the right")
        elif text == "left":
            servo.angle = 90
            sleep(0.25)
            print("motor to the left")
        elif text == "center":
            servo.angle = 0
            sleep(0.25)
            print("motor to the center")

    except sr.UnknownValueError:
        print("Could not understand the audio")
    except sr.RequestError as e:
        print(f"Could not request results; {e}")

# Main loop
while True:
    recognize_speech()
