
import asyncio
import edge_tts
import os

TEXT = """
Systems online.

I am ULTRON, your personal artificial intelligence system.
All subsystems are operational.

I have analyzed your request.
Processing information now.

Warning. Unauthorized access detected.
Initiating security protocols.

How may I assist you today?
"""

VOICES = [
    "en-US-GuyNeural",
    "en-US-ChristopherNeural",
    "en-US-EricNeural",
    "en-GB-RyanNeural",
]

OUTPUT_DIR = "voice_tests"

async def generate_voice(voice):
    filename = os.path.join(
        OUTPUT_DIR,
        f"{voice}.mp3"
    )

    print(f"Generating: {voice}")

    communicate = edge_tts.Communicate(
        TEXT,
        voice,
        rate="-10%",
        pitch="-5Hz"
    )

    await communicate.save(filename)
    print(f"Saved: {filename}")

async def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for voice in VOICES:
        try:
            await generate_voice(voice)
        except Exception as error:
            print(f"Failed: {voice} - {error}")

    print("\nVoice testing completed!")

if __name__ == "__main__":
    asyncio.run(main())
