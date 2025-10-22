import sys
import argparse
from loguru import logger
from ollama import chat
from fastrtc import ReplyOnPause, Stream, get_stt_model, get_tts_model
import time

# Initialize logging
logger.remove(0)
logger.add(sys.stderr, level="DEBUG")

# Initialize STT & TTS
logger.info("🔄 Initializing models...")
try:
    stt_model = get_stt_model()
    tts_model = get_tts_model()
    logger.info("✅ Models initialized")
except Exception as e:
    logger.error(f"❌ Model initialization failed: {e}")
    raise

# Pre-defined quick responses for common questions (from FAQs-Algoace.pdf)
QUICK_RESPONSES = {
    "who are you": "I'm Algoace AI assistant for software development.",
    "hello": "Hello! I'm Algoace AI. How can I help?",
    "hi": "Hi there! I'm here to help with software questions.",
    "what do you do": "Algoace creates custom software solutions and apps.",
    "help": "I assist with software development questions and Algoace services.",
    "services": "We build web apps, mobile apps, and enterprise solutions.",
    "technologies": "We use React, Node.js, Python, Java, AWS, and more.",
    "contact": "Visit algoace.com for contact information.",
    "pricing": "Contact us for custom pricing based on your project needs.",
    
    # FAQ answers from PDF
    "ui design": "Yes, we provide UI/UX design to ensure products are intuitive and visually appealing.",
    "ux design": "Yes, we provide UI/UX design to ensure products are intuitive and visually appealing.",
    "ui ux": "Yes, we provide UI/UX design to ensure products are intuitive and visually appealing.",
    "design": "Yes, we provide UI/UX design to ensure products are intuitive and visually appealing.",
    "mobile app": "Yes, we develop native iOS, Android and cross-platform mobile apps.",
    "ios": "Yes, we develop native iOS apps and cross-platform solutions.",
    "android": "Yes, we develop native Android apps and cross-platform solutions.",
    "react native": "Yes, we use React Native for cross-platform mobile development.",
    "web development": "We build modern responsive web applications using React and Node.js.",
    "react": "Yes, we specialize in React for frontend development.",
    "nodejs": "Yes, we use Node.js for backend API development.",
    "python": "Yes, we use Python for backend development and data processing.",
    "java": "Yes, we have expertise in Java for enterprise applications.",
    "aws": "Yes, we provide cloud deployment services on AWS, Azure and Google Cloud.",
    "cloud": "We provide cloud deployment on AWS, Azure and Google Cloud platforms.",
    "enterprise": "We build enterprise solutions including ERP, CRM and business applications.",
    "api": "We develop RESTful APIs and integrate third-party services.",
    "database": "We work with SQL and NoSQL databases like PostgreSQL, MongoDB.",
    "testing": "We ensure quality through automated testing, code reviews and QA processes.",
    "maintenance": "We provide ongoing maintenance and support for deployed applications.",
    "consultation": "We offer technical consultation and product discovery workshops."
}

def get_quick_response(transcript):
    """Get instant response without LLM for speed"""
    transcript_lower = transcript.lower().strip()
    
    # Remove common filler words for better matching
    transcript_clean = transcript_lower.replace("do you", "").replace("offer", "").replace("provide", "").replace("services", "").strip()
    
    # Check for exact matches first
    for key, response in QUICK_RESPONSES.items():
        if key in transcript_lower:
            return response
    
    # Enhanced pattern matching for UI/UX variations
    if any(pattern in transcript_lower for pattern in ["ui", "ux", "design", "user interface", "user experience"]):
        return "Yes, we provide UI/UX design to ensure products are intuitive and visually appealing."
    
    # Mobile app patterns
    elif any(pattern in transcript_lower for pattern in ["mobile", "app", "android", "ios", "react native"]):
        return "Yes, we develop native iOS, Android and cross-platform mobile apps."
    
    # Web development patterns
    elif any(pattern in transcript_lower for pattern in ["web", "website", "frontend", "react", "next", "nextjs", "next.js"]):
        return "We build modern responsive web applications using React and Node.js."
    
    # Backend/API patterns
    elif any(pattern in transcript_lower for pattern in ["backend", "api", "server", "nodejs", "python", "java"]):
        return "We develop robust backend APIs using Node.js, Python, and Java."
    
    # Cloud/DevOps patterns
    elif any(pattern in transcript_lower for pattern in ["cloud", "aws", "azure", "deployment", "hosting"]):
        return "We provide cloud deployment on AWS, Azure and Google Cloud platforms."
    
    # Database patterns
    elif any(pattern in transcript_lower for pattern in ["database", "sql", "mongodb", "postgresql"]):
        return "We work with SQL and NoSQL databases like PostgreSQL, MongoDB."
    
    # Pricing/Cost patterns
    elif any(pattern in transcript_lower for pattern in ["price", "cost", "expensive", "budget", "quote"]):
        return "Contact Algoace for custom pricing based on your project needs."
    
    # Enterprise patterns
    elif any(pattern in transcript_lower for pattern in ["enterprise", "erp", "crm", "business"]):
        return "We build enterprise solutions including ERP, CRM and business applications."
    
    # General technology question
    elif any(pattern in transcript_lower for pattern in ["technology", "tech", "stack", "tools"]):
        return "We use React, Node.js, Python, Java, AWS, and modern technologies."
    
    # Default fallback
    else:
        return "I'm Algoace AI assistant. Ask about our software services."

def ultra_fast_llm(transcript):
    """Ultra-fast LLM call with minimal tokens"""
    try:
        # Set a very short timeout and minimal tokens
        response = chat(
            model="mistral",
            messages=[
                # {"role": "system", "content": "Answer in max 8 words. You are Algoace AI."},
                # {"role": "user", "content": transcript[:50]}  # Limit input length too
                {"role": "system", "content": " You are Algoace AI. Answer in concise way."},
                {"role": "user", "content": transcript}  # Limit input length too
                
            ],
            options={"num_predict": 15, "temperature": 0},
        )
        result = response["message"]["content"].strip()
        # Ensure it's really short
        words = result.split()[:8]
        return " ".join(words)
    except Exception as e:
        logger.warning(f"LLM failed: {e}")
        return "Sorry, please ask about Algoace services."

def echo(audio):
    start_time = time.time()
    try:
        # Convert audio to text
        transcript = stt_model.stt(audio)
        logger.debug(f"🎤 Transcript: '{transcript}'")
        
        # Check if transcript is empty
        if not transcript or len(transcript.strip()) < 2:
            logger.warning("Empty transcript, skipping...")
            return
        
        # Try quick response first (instant)
        response_text = get_quick_response(transcript)
        logger.info(f"⚡ Quick response: '{response_text}'")
        
        # If no quick match and we have time, try LLM (with timeout)
        if response_text == "I'm Algoace AI assistant. Ask about our software services." and (time.time() - start_time) < 2:
            try:
                logger.info("🤖 Trying fast LLM...")
                llm_response = ultra_fast_llm(transcript)
                if llm_response and len(llm_response.strip()) > 3:
                    response_text = llm_response
                    logger.info(f"🤖 LLM response: '{response_text}'")
            except Exception as llm_error:
                logger.warning(f"LLM timeout/error: {llm_error}")
        
        elapsed = time.time() - start_time
        logger.debug(f"🤖 Final response: '{response_text}' (took {elapsed:.1f}s)")

        # Generate audio
        logger.info("🔊 Converting to speech...")
        try:
            for audio_chunk in tts_model.stream_tts_sync(response_text):
                yield audio_chunk
            logger.info("✅ Audio sent successfully")
        except Exception as tts_error:
            logger.error(f"❌ TTS Error: {tts_error}")
                
    except Exception as e:
        logger.error(f"❌ Echo error: {e}")
        # Emergency fallback
        try:
            emergency_response = "I'm Algoace AI assistant."
            for audio_chunk in tts_model.stream_tts_sync(emergency_response):
                yield audio_chunk
        except:
            pass

def create_stream():
    return Stream(ReplyOnPause(echo), modality="audio", mode="send-receive")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ultra-Fast Voice Chat")
    parser.add_argument("--phone", action="store_true", help="Launch with phone interface")
    args = parser.parse_args()

    logger.info("🚀 Starting ultra-fast voice chat...")
    stream = create_stream()

    if args.phone:
        logger.info("📞 Launching phone interface...")
        stream.fastphone()
    else:
        logger.info("🎙️ Launching Gradio UI...")
        stream.ui.launch()
