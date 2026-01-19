
import pyttsx3

class TextToSpeech:
    def __init__(self, rate: int = 150, volume: float = 1.0, voice_id: str = 'com.apple.speech.synthesis.voice.Alex'):
        # Initialize pyttsx3 engine
        self.engine = pyttsx3.init()
        
        # Set properties
        self.engine.setProperty('rate', rate)  # Speed of speech
        self.engine.setProperty('volume', volume)  # Volume level (0.0 to 1.0)
        
        # Set the voice (this is platform-dependent; you may need to adjust for Windows/Linux)
        voices = self.engine.getProperty('voices')
        for voice in voices:
            if voice.id == voice_id:
                self.engine.setProperty('voice', voice.id)
                break
    
    def speak(self, text: str) -> None:
        """
        Convert the given text to speech and play it.
        """
        self.engine.say(text)
        self.engine.runAndWait()

    def set_rate(self, rate: int) -> None:
        """
        Set the speech rate (words per minute).
        """
        self.engine.setProperty('rate', rate)

    def set_volume(self, volume: float) -> None:
        """
        Set the speech volume level.
        """
        self.engine.setProperty('volume', volume)

    def set_voice(self, voice_id: str) -> None:
        """
        Set the voice for the speech.
        """
        voices = self.engine.getProperty('voices')
        for voice in voices:
            if voice.id == voice_id:
                self.engine.setProperty('voice', voice.id)
                break

# Example usage
# if __name__ == "__main__":
#     tts = TextToSpeech(rate=150, volume=1.0, voice_id='com.apple.speech.synthesis.voice.Alex')
#     response = "Hello, my name is Vijay"
#     tts.speak(response)


# import pyttsx3
# import tempfile
# import os
# import uuid

# class TextToSpeech:
#     def __init__(self, rate: int = 150, volume: float = 1.0, voice_id: str = None):
#         self.engine = pyttsx3.init()
#         self.engine.setProperty('rate', rate)
#         self.engine.setProperty('volume', volume)

#         # Set voice if available
#         if voice_id:
#             voices = self.engine.getProperty('voices')
#             for voice in voices:
#                 if voice_id in voice.id:
#                     self.engine.setProperty('voice', voice.id)
#                     break

#     def speak(self, text: str) -> str:
#         """
#         Convert text to speech and return path to a WAV file.
#         """
#         # Always generate WAV because pyttsx3 uses WAV internally
#         file_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}.wav")

#         self.engine.save_to_file(text, file_path)
#         self.engine.runAndWait()

#         # Ensure file actually exists and is not empty
#         if os.path.exists(file_path) and os.path.getsize(file_path) > 44:
#             return file_path
#         else:
#             raise RuntimeError("TTS generated an empty or invalid audio file.")
