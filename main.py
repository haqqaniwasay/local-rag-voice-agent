import sys
import argparse
import requests
from bs4 import BeautifulSoup
from loguru import logger
from ollama import chat
from fastrtc import ReplyOnPause, Stream, get_stt_model, get_tts_model
import threading
import time

# LangChain + Chroma imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.docstore.document import Document

# Initialize STT & TTS (Kokoro via FastRTC)
logger.remove(0)
logger.add(sys.stderr, level="DEBUG")

logger.info("🔄 Initializing STT and TTS models...")
try:
    stt_model = get_stt_model()  # moonshine/base
    logger.info("✅ STT model (moonshine/base) initialized")
except Exception as e:
    logger.error(f"❌ Failed to initialize STT model: {e}")
    raise

try:
    tts_model = get_tts_model()  # kokoro (auto-handled by fastrtc)
    logger.info("✅ TTS model (kokoro) initialized")
except Exception as e:
    logger.error(f"❌ Failed to initialize TTS model: {e}")
    raise

# PRE-WARM THE OLLAMA MODEL TO AVOID FIRST-CALL DELAY
logger.info("🔥 Pre-warming Ollama model...")
try:
    chat(
        model="mistral",
        messages=[{"role": "user", "content": "Hi"}],
        options={"num_predict": 5}
    )
    logger.info("✅ Ollama model pre-warmed")
except Exception as e:
    logger.warning(f"⚠️ Model pre-warming failed: {e}")

DB_PATH = "./db"
PDF_PATH = "./data/FAQs-Algoace.pdf"  # make sure this file exists!


# ---------------------------------------
# STEP 1: PREPARE OR LOAD DOCUMENT STORE
# ---------------------------------------
def build_vector_store():
    logger.info("🔄 Building knowledge base from PDF and web data...")

    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # Optional web scrape
    url = "https://algoace.com"
    try:
        html = requests.get(url, timeout=10).text
        text = BeautifulSoup(html, "html.parser").get_text()
        chunks.append(Document(page_content=text, metadata={"source": url}))
        logger.info(f"🌐 Added web data from {url}")
    except Exception as e:
        logger.warning(f"Could not fetch web data: {e}")

    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    db = Chroma.from_documents(chunks, embeddings, persist_directory=DB_PATH)
    db.persist()
    logger.info("✅ Knowledge base built and saved!")
    return db


def load_vector_store():
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    return Chroma(persist_directory=DB_PATH, embedding_function=embeddings)


# DISABLE VECTOR DB FOR NOW TO SPEED UP STARTUP
db = None
logger.info("⚡ Vector database disabled for maximum speed")

# # Uncomment to re-enable RAG functionality:
# try:
#     db = load_vector_store()
#     if not db._collection.count():
#         raise ValueError("Empty DB, rebuilding...")
# except Exception:
#     db = build_vector_store()


# ---------------------------------------
# STEP 2: ECHO FUNCTION (VOICE PIPELINE)
# ---------------------------------------
def fast_response_without_rag(transcript):
    """Ultra-fast response without RAG for speed"""
    try:
        response = chat(
            model="mistral",
            messages=[
                {"role": "system", "content": "You are Algoace AI. Answer in max 6 words."},
                {"role": "user", "content": transcript[:30]}  # Limit input length
            ],
            options={"num_predict": 10, "temperature": 0},  # Even fewer tokens
        )
        result = response["message"]["content"].strip()
        # Ensure it's really short
        words = result.split()[:6]
        return " ".join(words)
    except Exception as e:
        logger.warning(f"Fast LLM failed: {e}")
        return "I'm Algoace AI assistant."

def echo(audio):
    start_time = time.time()
    try:
        # Convert audio to text
        transcript = stt_model.stt(audio)
        logger.debug(f"🎤 Transcript: '{transcript}'")
        
        # Check if transcript is empty or too short
        if not transcript or len(transcript.strip()) < 2:
            logger.warning("Empty or very short transcript, skipping...")
            return
        
        # TEMPORARILY DISABLE RAG FOR SPEED - JUST USE FAST MODE
        logger.info("⚡ Using fast mode (RAG temporarily disabled)")
        response_text = fast_response_without_rag(transcript)
        
        # Fallback if no response
        if not response_text or len(response_text.strip()) < 2:
            response_text = "I'm here to help with software questions."
        
        elapsed = time.time() - start_time
        logger.debug(f"🤖 Response: '{response_text}' (took {elapsed:.1f}s)")

        # Generate audio quickly
        logger.info("🔊 Converting to speech...")
        try:
            for audio_chunk in tts_model.stream_tts_sync(response_text):
                yield audio_chunk
            logger.info("✅ Audio response sent")
        except Exception as tts_error:
            logger.error(f"❌ TTS Error: {tts_error}")
                
    except Exception as e:
        logger.error(f"❌ Echo error: {e}")
        # Quick error response
        try:
            for audio_chunk in tts_model.stream_tts_sync("Sorry, please try again."):
                yield audio_chunk
        except:
            pass


# ---------------------------------------
# STEP 3: START STREAM
# ---------------------------------------
def create_stream():
    return Stream(ReplyOnPause(echo), modality="audio", mode="send-receive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local Voice Chat with Knowledge Base")
    parser.add_argument("--phone", action="store_true", help="Launch with FastRTC phone interface")
    args = parser.parse_args()

    stream = create_stream()

    if args.phone:
        logger.info("📞 Launching with FastRTC phone interface...")
        stream.fastphone()
    else:
        logger.info("🎙️ Launching Gradio UI with Knowledge Base...")
        stream.ui.launch()
