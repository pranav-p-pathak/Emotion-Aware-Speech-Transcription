import streamlit as st
import torch
import torchaudio
import numpy as np
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor
from models.asr.asr_inference import IndicSeamlessASR  # Import your ASR model
import librosa
from collections import defaultdict
import tempfile
import os
import time
import sounddevice as sd  # For audio recording
import soundfile as sf    # For saving audio files
from datetime import datetime

# Set page config
st.set_page_config(
    page_title="Audio Emotion Analyzer",
    page_icon="🎭",
    layout="wide"
)

# Custom CSS for styling - FIXED TRANSCRIPTION TEXT COLOR
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-bottom: 1rem;
    }
    .emotion-box {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        background-color: #f0f2f6;
    }
    .progress-bar {
        height: 20px;
        background-color: #e0e0e0;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .progress-fill {
        height: 100%;
        border-radius: 10px;
        background-color: #4CAF50;
        text-align: center;
        color: white;
        line-height: 20px;
    }
    .emoji {
        font-size: 1.5rem;
        margin-right: 0.5rem;
    }
    .transcription-box {
        padding: 1.5rem;
        background-color: #e8f5e9;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #4CAF50;
        color: #2c3e50 !important; /* Added text color */
    }
    .transcription-text {
        color: #2c3e50 !important;
        font-size: 1.1rem;
        line-height: 1.6;
    }
    .record-button {
        background-color: #ff4b4b;
        color: white;
        border: none;
        padding: 10px 20px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 50px;
        transition: all 0.3s;
    }
    .record-button:hover {
        background-color: #ff0000;
        transform: scale(1.05);
    }
    .record-button.recording {
        background-color: #ff0000;
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
</style>
""", unsafe_allow_html=True)

# Emotion emoji mapping
EMOTION_EMOJI = {
    "angry": "😡",
    "apologetic": "🙏",
    "base": "😐",
    "calm": "😌",
    "excited": "🤩",
    "fear": "😨",
    "happy": "😊",
    "sad": "😢",
    "unknown": "❓"
}

# Initialize session state
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'asr_loaded' not in st.session_state:
    st.session_state.asr_loaded = False
if 'processing' not in st.session_state:
    st.session_state.processing = False
if 'results' not in st.session_state:
    st.session_state.results = None
if 'transcription' not in st.session_state:
    st.session_state.transcription = None
if 'recording' not in st.session_state:
    st.session_state.recording = False
if 'audio_data' not in st.session_state:
    st.session_state.audio_data = None
if 'sample_rate' not in st.session_state:
    st.session_state.sample_rate = 16000

@st.cache_resource
def load_models():
    """Load emotion analysis models"""
    try:
        # Audio emotion model
        emotion_model_path = r"E:\emo transcirbe\wav2vec2_emotion_model"
        processor = Wav2Vec2Processor.from_pretrained(emotion_model_path)
        emotion_model = Wav2Vec2ForSequenceClassification.from_pretrained(emotion_model_path)
        
        labels = ['angry','apologetic','base','calm','excited','fear','happy','sad']
        
        return processor, emotion_model, labels
    except Exception as e:
        st.error(f"Error loading emotion models: {str(e)}")
        return None, None, None

@st.cache_resource
def load_asr_model():
    """Load ASR model for transcription"""
    try:
        asr_model = IndicSeamlessASR()
        return asr_model
    except Exception as e:
        st.error(f"Error loading ASR model: {str(e)}")
        return None

def detect_voice_activity_librosa(audio_path, top_db=25, frame_length=2048, hop_length=512):
    """Voice activity detection using librosa"""
    y, sr = librosa.load(audio_path, sr=16000)
    
    # Split on silence
    non_silent_intervals = librosa.effects.split(y, top_db=top_db, frame_length=frame_length, hop_length=hop_length)
    
    segments = []
    for start, end in non_silent_intervals:
        start_sec = start / sr
        end_sec = end / sr
        segment_audio = y[start:end]
        
        segments.append({
            'start_sec': start_sec,
            'end_sec': end_sec,
            'audio_array': segment_audio,
            'sample_rate': sr
        })
    
    return segments

def analyze_audio_segment_emotion(audio_array, sample_rate, processor, emotion_model, labels):
    """Analyze emotion for a single audio segment"""
    # Ensure proper length
    if len(audio_array) < sample_rate * 0.5:  # Minimum 0.5 seconds
        return "unknown", np.zeros(len(labels))
    
    # Convert to proper format for processor
    if isinstance(audio_array, np.ndarray):
        audio_array = audio_array.astype(np.float32)
    
    inputs = processor(audio_array, sampling_rate=sample_rate, return_tensors="pt", padding=True)
    
    with torch.no_grad():
        logits = emotion_model(**inputs).logits
    
    probs = torch.softmax(logits, dim=-1).numpy().flatten()
    predicted = labels[np.argmax(probs)]
    
    return predicted, probs

def analyze_continuous_emotion(audio_path, processor, emotion_model, labels):
    """Analyze emotion changes throughout the audio with timestamps"""
    segments = detect_voice_activity_librosa(audio_path)
    
    emotion_results = []
    current_emotion = None
    emotion_changes = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, segment in enumerate(segments):
        start_sec = segment['start_sec']
        end_sec = segment['end_sec']
        
        # Update progress
        progress = (i + 1) / len(segments)
        progress_bar.progress(progress)
        status_text.text(f"Analyzing segment {i+1} of {len(segments)}...")
        
        # Analyze emotion for this segment
        emotion, probs = analyze_audio_segment_emotion(
            segment['audio_array'], 
            segment['sample_rate'],
            processor,
            emotion_model,
            labels
        )
        
        emotion_results.append({
            'segment': i,
            'start_sec': start_sec,
            'end_sec': end_sec,
            'emotion': emotion,
            'confidence': np.max(probs),
            'probabilities': probs
        })
        
        # Detect emotion changes
        if emotion != current_emotion:
            emotion_changes.append({
                'timestamp_sec': start_sec,
                'from_emotion': current_emotion,
                'to_emotion': emotion,
                'confidence': np.max(probs)
            })
            current_emotion = emotion
    
    progress_bar.empty()
    status_text.empty()
    
    return emotion_results, emotion_changes

def transcribe_audio(audio_path, asr_model):
    """Transcribe audio using ASR model"""
    try:
        transcription = asr_model.transcribe(audio_path)
        return transcription
    except Exception as e:
        st.error(f"Error during transcription: {str(e)}")
        return "Transcription failed"

def display_results(emotion_results, emotion_changes, transcription):
    """Display analysis results in Streamlit"""
    
    # Show transcription with improved visibility
    st.markdown("### 📝 Transcription")
    st.markdown(
        f'<div class="transcription-box">'
        f'<div class="transcription-text">{transcription}</div>'
        f'</div>', 
        unsafe_allow_html=True
    )
    
    # Emotion timeline summary
    st.markdown("### 📈 Emotion Timeline Summary")
    
    emotion_durations = defaultdict(float)
    for result in emotion_results:
        duration = result['end_sec'] - result['start_sec']
        emotion_durations[result['emotion']] += duration
    
    total_duration = sum(emotion_durations.values())
    
    for emotion, duration in emotion_durations.items():
        percentage = (duration / total_duration) * 100
        emoji = EMOTION_EMOJI.get(emotion.lower(), "❓")
        
        col1, col2, col3 = st.columns([1, 3, 1])
        with col1:
            st.markdown(f"**{emotion.capitalize()}** {emoji}")
        with col2:
            st.markdown(f"""
            <div class="progress-bar">
                <div class="progress-fill" style="width: {percentage}%;">{percentage:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"**{duration:.1f}s**")
    
    # Emotion changes
    st.markdown("### 🔄 Emotion Changes")
    
    if not emotion_results:
        return

    changes = []
    current_emotion = emotion_results[0]['emotion']
    start_time = emotion_results[0]['start_sec']

    for i in range(1, len(emotion_results)):
        result = emotion_results[i]
        if result['emotion'] != current_emotion:
            # Emotion change detected → close previous segment
            changes.append({
                "start": start_time,
                "end": result['start_sec'],
                "emotion": current_emotion,
                "confidence": emotion_results[i-1]['confidence']
            })
            # Start new emotion segment
            current_emotion = result['emotion']
            start_time = result['start_sec']

    # Close the last one
    changes.append({
        "start": start_time,
        "end": emotion_results[-1]['end_sec'],
        "emotion": current_emotion,
        "confidence": emotion_results[-1]['confidence']
    })

    # Display changes
    for c in changes:
        emoji = EMOTION_EMOJI.get(c['emotion'].lower(), "❓")
        col1, col2, col3 = st.columns([2, 3, 2])
        with col1:
            st.markdown(f"**{c['start']:.1f}s - {c['end']:.1f}s**")
        with col2:
            st.markdown(f"### {emoji} {c['emotion'].capitalize()}")
        with col3:
            st.markdown(f"Confidence: **{c['confidence']:.2f}**")
    
    # Detailed segment analysis (collapsible)
    with st.expander("View Detailed Segment Analysis"):
        for result in emotion_results:
            emoji = EMOTION_EMOJI.get(result['emotion'].lower(), "❓")
            st.markdown(f"""
            **Segment {result['segment']+1}**: {result['start_sec']:.1f}s - {result['end_sec']:.1f}s  
            **Emotion**: {emoji} {result['emotion'].capitalize()}  
            **Confidence**: {result['confidence']:.2f}
            """)

def record_audio(duration=10, sample_rate=16000):
    """Record audio for a specified duration and sample rate"""
    st.info(f"Recording for {duration} seconds...")
    
    # Record audio
    audio_data = sd.rec(int(duration * sample_rate), 
                       samplerate=sample_rate, 
                       channels=1, 
                       dtype='float32')
    sd.wait()  # Wait until recording is finished
    
    return audio_data.flatten(), sample_rate

def save_audio(audio_data, sample_rate, filename):
    """Save audio data to a WAV file"""
    sf.write(filename, audio_data, sample_rate, subtype='PCM_16')
    return filename

def main():
    # Header
    st.markdown('<h1 class="main-header">🎭 Audio Emotion Analyzer</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("Settings")
        st.info("Upload an audio file or record your voice to analyze its emotional content")
        
        # Recording options
        st.subheader("Recording Options")
        record_duration = st.slider("Recording duration (seconds)", 3, 30, 10)
        
        # Record button
        if st.button("🎤 Record Audio", key="record_button", use_container_width=True):
            st.session_state.recording = True
        
        # File uploader
        uploaded_file = st.file_uploader("Or choose an audio file", type=['wav', 'mp3', 'm4a', 'ogg'])
        
        # Load models buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Load Emotion Models", type="primary", use_container_width=True):
                with st.spinner("Loading emotion analysis models..."):
                    processor, emotion_model, labels = load_models()
                    if processor and emotion_model:
                        st.session_state.processor = processor
                        st.session_state.emotion_model = emotion_model
                        st.session_state.labels = labels
                        st.session_state.model_loaded = True
                        st.success("Emotion models loaded!")
                    else:
                        st.error("Failed to load emotion models")
        
        with col2:
            if st.button("Load ASR Model", use_container_width=True):
                with st.spinner("Loading ASR model..."):
                    asr_model = load_asr_model()
                    if asr_model:
                        st.session_state.asr_model = asr_model
                        st.session_state.asr_loaded = True
                        st.success("ASR model loaded!")
                    else:
                        st.error("Failed to load ASR model")
    
    # Handle recording
    if st.session_state.get('recording', False):
        audio_data, sample_rate = record_audio(record_duration, 16000)
        st.session_state.audio_data = audio_data
        st.session_state.sample_rate = sample_rate
        st.session_state.recording = False
        
        # Save recorded audio to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            save_audio(audio_data, sample_rate, tmp_file.name)
            st.session_state.recorded_file_path = tmp_file.name
        
        st.success("Recording completed!")
        st.audio(st.session_state.recorded_file_path, format='audio/wav')
    
    # Main content
    if not st.session_state.model_loaded or not st.session_state.asr_loaded:
        st.warning("Please load both the emotion and ASR models first using the buttons in the sidebar")
        return
    
    # Check if we have audio to process (either uploaded or recorded)
    audio_to_process = None
    if uploaded_file is not None:
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            audio_to_process = tmp_file.name
    elif hasattr(st.session_state, 'recorded_file_path'):
        audio_to_process = st.session_state.recorded_file_path
    
    if audio_to_process:
        # Display audio player
        st.audio(audio_to_process, format='audio/wav')
        
        # Analyze button
        if st.button("Analyze Audio", type="primary", use_container_width=True):
            st.session_state.processing = True
            st.session_state.results = None
            st.session_state.transcription = None
            
            with st.spinner("Processing audio..."):
                try:
                    # Transcribe audio
                    transcription = transcribe_audio(audio_to_process, st.session_state.asr_model)
                    st.session_state.transcription = transcription
                    
                    # Analyze emotions
                    emotion_results, emotion_changes = analyze_continuous_emotion(
                        audio_to_process, 
                        st.session_state.processor, 
                        st.session_state.emotion_model, 
                        st.session_state.labels
                    )
                    
                    st.session_state.results = {
                        'emotion_results': emotion_results,
                        'emotion_changes': emotion_changes
                    }
                    
                except Exception as e:
                    st.error(f"Error during analysis: {str(e)}")
                finally:
                    # Clean up temporary file
                    if uploaded_file is not None:
                        os.unlink(audio_to_process)
                    st.session_state.processing = False
        
        # Display results if available
        if st.session_state.results and st.session_state.transcription:
            display_results(
                st.session_state.results['emotion_results'], 
                st.session_state.results['emotion_changes'],
                st.session_state.transcription
            )
    else:
        st.info("Please upload an audio file or record your voice to begin analysis")
        
        # Example section
        st.markdown("---")
        st.markdown("### ℹ️ How to use")
        st.markdown("""
        1. Load both the emotion analysis and ASR models using the buttons in the sidebar
        2. Either record your voice or upload an audio file (WAV, MP3, M4A, or OGG format)
        3. Click the 'Analyze Audio' button
        4. View the transcription and emotional analysis
        
        The analyzer will:
        - Transcribe the audio to text
        - Detect emotional segments throughout the audio
        - Show when emotions change
        - Display confidence levels for each emotion detection
        """)

if __name__ == "__main__":
    main()