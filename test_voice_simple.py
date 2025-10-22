import sys
import argparse
from loguru import logger
from ollama import chat
from fastrtc import ReplyOnPause, Stream, get_stt_model, get_tts_model

# Initialize logging
logger.remove(0)
logger.add(sys.stderr, level="DEBUG")

# Initialize STT & TTS with better error handling
logger.info("🔄 Initializing STT and TTS models...")
try:
    stt_model = get_stt_model()
    logger.info("✅ STT model initialized")
except Exception as e:
    logger.error(f"❌ STT initialization failed: {e}")
    raise

try:
    tts_model = get_tts_model()
    logger.info("✅ TTS model initialized")
except Exception as e:
    logger.error(f"❌ TTS initialization failed: {e}")
    raise


def simple_echo(audio):
    """Simple echo function without RAG for testing"""
    try:
        logger.info("📥 Processing audio input...")
        
        # Test if audio input is valid
        if audio is None:
            logger.warning("⚠️ Received None audio input")
            return
            
        # Convert audio to text
        transcript = stt_model.stt(audio)
        logger.info(f"🎤 Transcript: '{transcript}' (length: {len(transcript) if transcript else 0})")
        
        # Check if we got a valid transcript
        if not transcript or len(transcript.strip()) < 1:
            logger.warning("⚠️ Empty or invalid transcript - maybe speak louder or clearer?")
            # Provide feedback to user
            feedback_text = "I didn't catch that. Could you please speak again?"
            logger.info(f"🔊 Speaking: '{feedback_text}'")
            for audio_chunk in tts_model.stream_tts_sync(feedback_text):
                yield audio_chunk
            return
        
        # Simple response without RAG
        response = chat(
            model="mistral",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Respond briefly and naturally for speech output. Don't use emojis or special characters. Keep responses under 30 words."
                },
                {"role": "user", "content": f"User said: {transcript}"}
            ],
            options={"num_predict": 100}
        )
        
        response_text = response["message"]["content"].strip()
        logger.info(f"🤖 Response: '{response_text}'")
        
        # Convert response to audio
        logger.info("🔊 Converting response to speech...")
        try:
            for audio_chunk in tts_model.stream_tts_sync(response_text):
                yield audio_chunk
            logger.info("✅ Audio response sent")
        except Exception as tts_error:
            logger.error(f"❌ TTS Error: {tts_error}")
            
    except Exception as e:
        logger.error(f"❌ Echo function error: {e}")
        # Try to provide audio feedback about the error
        try:
            error_message = "Sorry, I had a technical problem. Please try again."
            for audio_chunk in tts_model.stream_tts_sync(error_message):
                yield audio_chunk
        except:
            logger.error("❌ Could not generate error message audio")


def create_stream():
    return Stream(ReplyOnPause(simple_echo), modality="audio", mode="send-receive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple Voice Chat Test")
    parser.add_argument("--phone", action="store_true", help="Launch with phone interface")
    args = parser.parse_args()

    logger.info("🚀 Starting simple voice chat test...")
    stream = create_stream()

    if args.phone:
        logger.info("📞 Launching phone interface...")
        stream.fastphone()
    else:
        logger.info("🎙️ Launching Gradio UI...")
        stream.ui.launch()
