import sys
import argparse
import requests
from bs4 import BeautifulSoup
from loguru import logger
from ollama import chat
from fastrtc import ReplyOnPause, Stream, get_stt_model, get_tts_model

# LangChain + Chroma imports for RAG functionality
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.docstore.document import Document

# Initialize STT & TTS models
stt_model = get_stt_model()  # moonshine/base
tts_model = get_tts_model()  # kokoro

logger.remove(0)
logger.add(sys.stderr, level="DEBUG")

# Configuration
DB_PATH = "./db"
PDF_PATH = "./data/FAQs-Algoace.pdf"  # make sure this file exists!


# ---------------------------------------
# VECTOR STORE SETUP
# ---------------------------------------
def build_vector_store():
    logger.info("🔄 Building knowledge base from PDF...")

    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # Optional: Add web scraping if needed
    # url = "https://algoace.com"
    # try:
    #     html = requests.get(url, timeout=10).text
    #     text = BeautifulSoup(html, "html.parser").get_text()
    #     chunks.append(Document(page_content=text, metadata={"source": url}))
    #     logger.info(f"🌐 Added web data from {url}")
    # except Exception as e:
    #     logger.warning(f"Could not fetch web data: {e}")

    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    db = Chroma.from_documents(chunks, embeddings, persist_directory=DB_PATH)
    db.persist()
    logger.info("✅ Knowledge base built and saved!")
    return db


def load_vector_store():
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    return Chroma(persist_directory=DB_PATH, embedding_function=embeddings)


# Initialize vector store
try:
    db = load_vector_store()
    if not db._collection.count():
        raise ValueError("Empty DB, rebuilding...")
    logger.info("📚 Loaded existing knowledge base")
except Exception as e:
    logger.info(f"Building new knowledge base: {e}")
    db = build_vector_store()


# ---------------------------------------
# ENHANCED ECHO FUNCTION WITH RAG
# ---------------------------------------
def echo(audio):
    transcript = stt_model.stt(audio)
    logger.debug(f"🎤 Transcript: {transcript}")
    
    # Perform similarity search in the knowledge base
    results = db.similarity_search(transcript, k=3)
    context = "\n\n".join([r.page_content for r in results]) if results else ""
    
    # Create prompt with context from knowledge base
    if context:
        prompt = f"""
        You are an expert software architect. Use the following context to answer the question.
        If the answer is not found in the context, say you don't know and provide general guidance.
        Your output will be converted to audio so don't include emojis or special characters.
        Respond in a short and concise way.
        
        Context:
        {context}
        
        User: {transcript}
        """
    else:
        prompt = transcript
    
    response = chat(
        model="mistral",
        messages=[
            {
                "role": "system",
                "content": "You are an expert software architect. Your goal is to demonstrate your capabilities in a succinct way. Your output will be converted to audio so don't include emojis or special characters in your answers. Respond to what the user said in a short and concise way.",
            },
            {"role": "user", "content": prompt},
        ],
        options={"num_predict": 200},
    )
    response_text = response["message"]["content"]
    logger.debug(f"🤖 Response: {response_text}")
    
    # Stream TTS audio
    for audio_chunk in tts_model.stream_tts_sync(response_text):
        yield audio_chunk


def create_stream():
    return Stream(ReplyOnPause(echo), modality="audio", mode="send-receive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local Voice Chat with Knowledge Base")
    parser.add_argument(
        "--phone",
        action="store_true",
        help="Launch with FastRTC phone interface (get a temp phone number)",
    )
    args = parser.parse_args()

    stream = create_stream()

    if args.phone:
        logger.info("📞 Launching with FastRTC phone interface...")
        stream.fastphone()
    else:
        logger.info("🎙️ Launching with Gradio UI...")
        stream.ui.launch()
