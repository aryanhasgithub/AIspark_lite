import threading
import time
import os
import uuid
import asyncio
import edge_tts
import pygame
import speech_recognition as sr
import requests
from datetime import datetime
import pyjokes
import wikipedia
import pyaudio
import re
from google import genai
import PIL.Image
import cv2
import sqlite3
import pandas as pd
import numpy as np
from openwakeword.model import Model
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Initialize pygame mixer (used for TTS)
pygame.mixer.init()

# Initialize the Gemini client with API key from environment variable
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class Assistant:
    def __init__(self):
        # Load configuration from environment variables
        self.weather_api_key = os.getenv("WEATHER_API_KEY")
        self.city_name = os.getenv("CITY_NAME", "Ghaziabad")  # Default to Ghaziabad if not set
        
        # Validate that required environment variables are present
        self._validate_env_vars()

        # For voice recognition
        self.recognizer = sr.Recognizer()
        self.mic = sr.Microphone()

        # TTS: Using edge_tts for streaming TTS with pygame playback.
        self.speak_thread = None

        # Initialize OpenWakeWord model
        self.owwModel = Model(
            wakeword_models=["hey_rhasspy"],
            inference_framework='onnx'
        )
        # Set parameters for audio stream
        self.CHUNK_SIZE = 1280
        self.SAMPLE_RATE = 16000

    def _validate_env_vars(self):
        """Validate that all required environment variables are present."""
        required_vars = [
            "GEMINI_API_KEY",
            "WEATHER_API_KEY"
        ]
        
        missing_vars = []
        for var in required_vars:
            if not os.getenv(var):
                missing_vars.append(var)
        
        if missing_vars:
            raise ValueError(f"Missing required environment variables: {', '.join(missing_vars)}")
        
        print("All required environment variables loaded successfully!")

    def speak(self, message):
        """Speak the message using edge‑tts streaming and pygame for playback."""
        self.interrupt_speech()
        print("Speaking:", message)
        
        def _speak():
            filename = f"{uuid.uuid4()}.mp3"
            try:
                # Asynchronously stream TTS audio and save to file.
                asyncio.run(self._speak_async(message, filename))
                pygame.mixer.music.load(filename)
                pygame.mixer.music.play()
                # Wait until playback finishes or is interrupted.
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
            except Exception as e:
                print("Error during TTS playback:", e)
            finally:
                if os.path.exists(filename):
                    os.remove(filename)
                    
        self.speak_thread = threading.Thread(target=_speak)
        self.speak_thread.start()

    async def _speak_async(self, message, filename):
        communicate = edge_tts.Communicate(message, voice="en-US-AriaNeural")
        with open(filename, "wb") as f:
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    f.write(chunk["data"])

    def interrupt_speech(self):
        """Stop any ongoing TTS playback."""
        try:
            pygame.mixer.music.stop()
        except Exception as e:
            print("Error stopping TTS playback:", e)
        if self.speak_thread and self.speak_thread.is_alive():
            self.speak_thread.join(timeout=0.5)

    def process_command(self, command):
        print(f"Processing command: {command}")
        if "weather" in command:
            self.get_weather(self.city_name)
        elif "time" in command:
            t = datetime.now().strftime('%I:%M %p')
            self.speak(t)
        elif "joke" in command:
            j = pyjokes.get_joke()
            self.speak(j)
        elif "wikipedia" in command:
            title = command.replace("ask", "").replace("wikipidia", "").replace("about", "").strip().replace("wikipedia", "")
            summary = wikipedia.summary(title, sentences=4)
            self.speak(summary)
        elif "recognise this image" in command or "recognize this image" in command:
            cap = cv2.VideoCapture(0)
            ret, frame = cap.read()
            cv2.imshow("Captured Image", frame)  # Show the image
            cv2.imwrite("selfie.jpg", frame)  # Save the image
            cv2.waitKey(2000)
            self.reco()
            cap.release()
            cv2.destroyAllWindows()
        elif "remember" in command:
            remem = command.replace("remember", "").strip()
            self.remember(remem)
        elif "recall" in command:
            self.whatWasRemembered() 
        elif "clean all memory" in command:
            self.cleanallMemory()  
        elif "forget" in command:
            forget = command.replace("forget", "").strip()
            self.forget(forget)        
        else:
            self.send_to_gemini(command)         

    def get_weather(self, city_name):
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city_name}&appid={self.weather_api_key}&units=metric"
        response = requests.get(url)
        weather_data = response.json()
        if weather_data["cod"] == 200:
            main_weather = weather_data["main"]
            weather_desc = weather_data["weather"][0]["description"]
            temperature = main_weather["temp"]
            humidity = main_weather["humidity"]
            weather_report = f"The current temperature in {city_name} is {temperature}°C with {weather_desc}. Humidity is {humidity}%."
            self.speak(weather_report)
            print(weather_report)
        else:
            self.speak("Sorry, I couldn't fetch the weather data.")
            print("Error fetching weather data.")

    def send_to_gemini(self, command):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=command+" Please answer in brief and concise manner. Not more than 40 words.",
            )
            print(response.text)
            self.speak(response.text.replace("*", ""))
        except Exception as e:
            print(f"Error with Gemini API: {e}")
            self.speak("Sorry, I encountered an error processing your request.")
    
    def remember(self, remem):
        conn = sqlite3.connect("remember.db")
        cursor = conn.cursor()
        # Create table if it doesn't exist
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS remember (
                remember TEXT
            )
        """)
        # Insert the value
        cursor.execute("INSERT INTO remember (remember) VALUES (?)", (remem,))
        conn.commit()
        conn.close()
        self.speak("Saved " + remem)  

    def whatWasRemembered(self):
        conn = sqlite3.connect("remember.db")
        try:
            hi = pd.read_sql("SELECT * FROM remember", conn)
            fo = [f"{idx}: {value}" for idx, value in enumerate(hi.iloc[:, 0], start=1)]
            my_string = "\n".join(fo)
            print(my_string)
            if my_string:
                self.speak(my_string)
            else:
                self.speak("No memories found")
                print("No memories found")
        except:
            self.speak("No memories found")
            print("No memories found")
        finally:
            conn.close()

    def cleanallMemory(self):
        conn = sqlite3.connect("remember.db")
        cursor = conn.cursor()
        cursor.execute("DELETE FROM remember")
        conn.commit()
        conn.close()
        self.speak("All memories deleted")
        print("All memories deleted")

    def forget(self, forget):
        conn = sqlite3.connect("remember.db")
        cursor = conn.cursor()
        cursor.execute("DELETE FROM remember WHERE remember = ?", (forget,))
        conn.commit()
        conn.close()
        self.speak("Deleted")
        print("Deleted")

    def reco(self):
        try:
            image = PIL.Image.open('selfie.jpg')
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=["What is this image? (if you could recognize a particular model of lets say smartphone or anything it is better)", image]
            )
            print(response.text)
            self.speak(response.text.replace("*", ""))
        except Exception as e:
            print(f"Error recognizing image: {e}")
            self.speak("Sorry, I couldn't recognize the image.")

    def listen_to_voice(self):
        CHUNK_SIZE = 1280
        FORMAT = pyaudio.paInt16
        CHANNELS = 1
        RATE = 16000
        COOLDOWN_TIME = 2
        print("Listening for 'hey rhaspy' to activate...")
        audio = pyaudio.PyAudio()
        mic_stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK_SIZE)
        last_detection_time = 0 
        # Load OpenWakeWord model
        owwModel = Model(
            wakeword_models=["hey_rhasspy"],
            inference_framework='onnx'
        )

        print("Listening for 'Hey Rhasspy'...")

        while True:
            # Get audio
            audio_data = np.frombuffer(mic_stream.read(CHUNK_SIZE), dtype=np.int16)
            
            # Feed to OpenWakeWord model
            prediction = owwModel.predict(audio_data)
            
            # Check if 'Hey Rhasspy' is detected
            if prediction.get("hey_rhasspy", 0) > 0.7:
                current_time = time.time()
                
                # Only trigger if enough time has passed since last detection
                if current_time - last_detection_time > COOLDOWN_TIME:
                    print("Wake word detected!")
                    last_detection_time = current_time
                    self.play_sound()  # Play activation sound
                    self.listen_for_commands()
                    
                    # Add a pause after command processing to clear audio buffer
                    time.sleep(0.5)
                    
                    # Flush the audio buffer to prevent false triggers
                    while mic_stream.get_read_available() > 0:
                        mic_stream.read(CHUNK_SIZE)
                    
                    # Update last detection time again to prevent immediate retrigger
                    last_detection_time = time.time()
    
                
    def listen_for_commands(self):
        try:
            with self.mic as source:
                self.recognizer.adjust_for_ambient_noise(source)
                print("Listening for command...")
                audio = self.recognizer.listen(source)
            command = self.recognize_command(audio)
            print(f"Detected command: {command}")
            self.process_command(command)
        except sr.UnknownValueError:
            print("Could not understand the audio.")
        except sr.RequestError:
            print("Could not request results from Google Speech Recognition service.")
        except sr.WaitTimeoutError:
            print("No input detected in time.")
        finally:
            print("Listening for the wake word again...")
            print("done")
                
    def recognize_command(self, audio):
        return self.recognizer.recognize_google(audio).lower()

    def play_sound(self):
        # Play the prompt sound using pygame mixer.
        if os.path.exists('plop.mp3'):
            pygame.mixer.music.load('plop.mp3')
            pygame.mixer.music.play()

if __name__ == "__main__":
    try:
        # Instantiate the assistant - credentials will be loaded from .env file
        assistant = Assistant()
        assistant.listen_to_voice()
    except ValueError as e:
        print(f"Configuration Error: {e}")
        print("Please check your .env file and ensure all required variables are set.")
    except Exception as e:
        print(f"Error starting assistant: {e}")