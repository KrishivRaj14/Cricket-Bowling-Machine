import speech_recognition as sr
import sounddevice
from gpiozero import AngularServo
from time import sleep

# Initialize recognizer
rec = sr.Recognizer()
rec.energy_threshold = 400 
servo = AngularServo(18, min_pulse_width=0.0005, max_pulse_width=0.0025)

# Function to capture audio and recognize speech
def recognize_speech():
    # Use the microphone as source for input (specify the microphone index)
    with sr.Microphone() as source:  
        # Adjusting for ambient noise
        rec.adjust_for_ambient_noise(source, duration=1)      
        print("Listening...")
        audio = rec.listen(source, timeout=5)
 
        try:
            # Recognize speech using Google Web Speech API
            text = rec.recognize_google(audio, language="en-EN") 
            print(f"You said: {text}")
            if(text == "right"):
                servo.angle = -90
                sleep(0.25)
                print("motor to the right")
            elif(text == "left"):
                servo.angle = 90
                sleep(0.25)
                print("motor to the left")
            elif(text == "Center"):
                servo.angle = 0
                sleep(0.25)
                print("motor to the center")

        except sr.UnknownValueError:
            print("Google Web Speech API could not understand the audio")
        except sr.RequestError as e:
            print(f"Could not request results from Google Web Speech API; {e}")

# Main function
while True:
    if __name__ == "__main__":
        recognize_speech()	
