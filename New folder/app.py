
import asyncio
import html
import queue
import threading

import av
import numpy as np
import streamlit as st

from dotenv import load_dotenv
from google.genai import types

from streamlit_webrtc import (
    WebRtcMode,
    create_audio_sink_track,
    create_pcm_audio_source_track,
    webrtc_streamer,
)

from gemini_bridge import get_gemini_client, get_live_config

load_dotenv()

SAMPLE_RATE = 24000

# Separate Gemini model for Smart Chat.
SMART_CHAT_MODEL = "gemini-3.5-flash-lite"

SMART_CHAT_INSTRUCTION = """
You are AURA, a friendly, intelligent, helpful AI companion.

Your personality:
- Warm, natural, and conversational.
- Helpful without sounding robotic.
- Explain difficult concepts clearly.
- Give practical answers and examples when useful.
- Keep simple answers concise.
- Respond in the same language as the user when appropriate.
"""


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AURA | AI Voice Companion",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------
# VOICE ENGINE
# --------------------------------------------------

class AuraBridge:

    def __init__(self, audio_output):

        self.audio_output = audio_output

        self.input_queue = queue.Queue(maxsize=200)
        self.events = queue.Queue(maxsize=500)

        self.stop_event = threading.Event()

        self.resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=16000,
        )

        self.thread = None
        self.loop = None

        self.sent_count = 0
        self.received_count = 0

        self.pending_output_text = ""

    @property
    def is_running(self):
        return self.thread is not None and self.thread.is_alive()

    def add_event(self, role, content):

        try:
            self.events.put_nowait({
                "role": role,
                "content": content,
            })

        except queue.Full:
            pass

    def start(self):

        if self.is_running:
            return

        self.stop_event.clear()
        self.pending_output_text = ""

        self.resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=16000,
        )

        try:
            self.audio_output.clear()
        except Exception:
            pass

        self.thread = threading.Thread(
            target=self.run_loop,
            daemon=True,
            name="AURA-Gemini-Bridge",
        )

        self.thread.start()

        print("AURA bridge starting...", flush=True)

    def stop(self):

        self.stop_event.set()

        try:
            self.audio_output.clear()
        except Exception:
            pass

        print("AURA bridge stopping...", flush=True)

    def push_input(self, frame):

        if self.stop_event.is_set():
            return

        try:

            converted_frames = self.resampler.resample(frame)

            for converted in converted_frames:

                audio_array = converted.to_ndarray()

                audio_data = audio_array.astype(
                    np.int16,
                    copy=False,
                ).tobytes()

                if not audio_data:
                    continue

                try:
                    self.input_queue.put_nowait(audio_data)

                except queue.Full:

                    try:
                        self.input_queue.get_nowait()
                        self.input_queue.put_nowait(audio_data)

                    except queue.Empty:
                        pass

        except Exception as error:

            print(
                "MICROPHONE PROCESSING ERROR:",
                repr(error),
                flush=True,
            )

    def run_loop(self):

        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

        try:

            self.loop.run_until_complete(
                self.gemini_worker()
            )

        except Exception as error:

            print(
                "AURA EVENT LOOP ERROR:",
                repr(error),
                flush=True,
            )

        finally:

            pending = asyncio.all_tasks(self.loop)

            for task in pending:
                task.cancel()

            if pending:

                self.loop.run_until_complete(
                    asyncio.gather(
                        *pending,
                        return_exceptions=True,
                    )
                )

            self.loop.close()
            self.loop = None

            print("AURA event loop closed.", flush=True)

    async def gemini_worker(self):

        client = get_gemini_client()

        try:

            async with client.aio.live.connect(
                model="gemini-4-live",
                config=get_live_config(),
            ) as session:

                print(
                    "AURA connected to Gemini Live!",
                    flush=True,
                )

                self.add_event(
                    "system",
                    "AURA is connected. Start speaking!",
                )

                async def send_audio():

                    while not self.stop_event.is_set():

                        try:
                            audio_data = self.input_queue.get_nowait()

                        except queue.Empty:
                            await asyncio.sleep(0.01)
                            continue

                        await session.send_realtime_input(
                            audio=types.Blob(
                                data=audio_data,
                                mime_type="audio/pcm;rate=16000",
                            )
                        )

                        self.sent_count += 1

                        if self.sent_count % 100 == 0:

                            print(
                                "AUDIO SENT:",
                                self.sent_count,
                                flush=True,
                            )

                async def receive_audio():

                    while not self.stop_event.is_set():

                        async for response in session.receive():

                            if self.stop_event.is_set():
                                break

                            content = response.server_content

                            if not content:
                                continue

                            # USER TRANSCRIPTION

                            if content.input_transcription:

                                text = content.input_transcription.text

                                if text:

                                    print(
                                        "YOU:",
                                        text,
                                        flush=True,
                                    )

                                    self.add_event(
                                        "user",
                                        text,
                                    )

                            # AURA TRANSCRIPTION
                            # Buffer all chunks until the turn is complete.

                            if content.output_transcription:

                                text = content.output_transcription.text

                                if text:

                                    self.pending_output_text += text

                                    print(
                                        "AURA CHUNK:",
                                        text,
                                        flush=True,
                                    )

                            # AUDIO OUTPUT

                            if content.model_turn:

                                for part in content.model_turn.parts:

                                    if not part.inline_data:
                                        continue

                                    audio_data = part.inline_data.data

                                    if audio_data:

                                        self.received_count += 1

                                        self.audio_output.push(
                                            audio_data
                                        )

                            # DISPLAY COMPLETE RESPONSE

                            if content.turn_complete:

                                complete_response = (
                                    self.pending_output_text.strip()
                                )

                                if complete_response:

                                    print(
                                        "AURA COMPLETE:",
                                        complete_response,
                                        flush=True,
                                    )

                                    self.add_event(
                                        "assistant",
                                        complete_response,
                                    )

                                self.pending_output_text = ""

                                print(
                                    "AURA finished speaking.",
                                    flush=True,
                                )

                sender = asyncio.create_task(send_audio())
                receiver = asyncio.create_task(receive_audio())

                try:

                    done, pending = await asyncio.wait(
                        [sender, receiver],
                        return_when=asyncio.FIRST_COMPLETED,
                    )

                    for task in done:

                        if not task.cancelled():

                            error = task.exception()

                            if error:

                                print(
                                    "GEMINI TASK ERROR:",
                                    repr(error),
                                    flush=True,
                                )

                finally:

                    sender.cancel()
                    receiver.cancel()

                    await asyncio.gather(
                        sender,
                        receiver,
                        return_exceptions=True,
                    )

        except asyncio.CancelledError:
            raise

        except Exception as error:

            print(
                "GEMINI CONNECTION ERROR:",
                repr(error),
                flush=True,
            )

            self.add_event(
                "system",
                "AURA encountered a connection problem. Please reconnect.",
            )

        finally:

            print(
                "AURA Gemini session closed.",
                flush=True,
            )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "page" not in st.session_state:
    st.session_state.page = "Home"

# Voice conversation history.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Separate Smart Chat history.
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

if "conversation_count" not in st.session_state:
    st.session_state.conversation_count = 1

if "voice_requested" not in st.session_state:
    st.session_state.voice_requested = False

if "audio_output" not in st.session_state:

    st.session_state.audio_output = create_pcm_audio_source_track(
        key="aura_pcm_output",
        sample_rate=SAMPLE_RATE,
        ptime=0.020,
    )

if "aura_bridge" not in st.session_state:

    st.session_state.aura_bridge = AuraBridge(
        st.session_state.audio_output
    )

bridge = st.session_state.aura_bridge
audio_output = st.session_state.audio_output


# --------------------------------------------------
# MICROPHONE TRACK
# --------------------------------------------------

def microphone_callback(frame: av.AudioFrame):
    bridge.push_input(frame)


audio_input = create_audio_sink_track(
    microphone_callback,
    key="aura_microphone_input",
)


def on_webrtc_change():

    ctx = st.session_state.get("aura_voice_connection")

    if ctx is None:
        return

    if ctx.state.playing:

        if not bridge.is_running:
            bridge.start()

    elif not ctx.state.signalling:

        bridge.stop()


# --------------------------------------------------
# DESIGN
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #373653;
    --muted: #777894;
    --lavender: #aaa8ed;
    --lavender-deep: #8885d9;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background:
        radial-gradient(ellipse at 12% 12%, rgba(255,255,255,.95), transparent 34%),
        radial-gradient(ellipse at 88% 8%, rgba(190,190,255,.60), transparent 35%),
        linear-gradient(135deg, #e9eaff 0%, #d9ddfb 48%, #eeeaff 100%);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
#MainMenu, footer { visibility: hidden; }

.block-container {
    max-width: 1320px;
    padding-top: 1.3rem;
    padding-bottom: 2.5rem;
}

[data-testid="stSidebar"] {
    background: rgba(245,246,255,.88);
    border-right: 1px solid rgba(255,255,255,.75);
}

[data-testid="stSidebar"] * {
    color: var(--ink);
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: 5px;
    color: #7775c9;
}

.brand-subtitle {
    color: #8585a6;
    font-size: 9px;
    letter-spacing: 3px;
    margin-top: -5px;
}

.side-caption {
    color: #8585a6;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    margin: 28px 0 10px;
}

.side-note {
    color: #777894;
    font-size: 12px;
    line-height: 1.7;
}

.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 28px;
}

.top-brand {
    font-family: 'Manrope', sans-serif;
    color: #7775c9;
    font-weight: 800;
    letter-spacing: 4px;
    font-size: 18px;
}

.top-pill {
    color: #7775a8;
    background: rgba(255,255,255,.42);
    border: 1px solid rgba(255,255,255,.75);
    padding: 9px 16px;
    border-radius: 30px;
    font-size: 11px;
    letter-spacing: 1px;
}

.hero {
    text-align: center;
    padding: 20px 12px 0;
}

.eyebrow {
    color: #8585b0;
    text-transform: uppercase;
    letter-spacing: 3px;
    font-size: 10px;
    font-weight: 700;
}

.hero h1 {
    color: #454465;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(34px,5vw,54px);
    font-weight: 700;
    letter-spacing: -2px;
    margin: 10px 0 7px;
}

.hero h1 span {
    background: linear-gradient(90deg,#8f8be0,#b68fda);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #777894;
    font-size: 14px;
    margin: 0 auto;
    max-width: 480px;
    line-height: 1.7;
}

.orb-stage {
    height: 300px;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    margin: 8px auto 0;
    overflow: hidden;
}

.orb-halo {
    position: absolute;
    width: 245px;
    height: 245px;
    border-radius: 50%;
    background: radial-gradient(circle,rgba(255,255,255,.95) 0%,rgba(187,190,255,.42) 48%,rgba(187,190,255,0) 73%);
    filter: blur(8px);
}

.aura-orb {
    width: 190px;
    height: 190px;
    position: relative;
    border-radius: 44% 56% 52% 48% / 48% 43% 57% 52%;
    background:
      radial-gradient(ellipse at 27% 22%,rgba(255,255,255,.98) 0 5%,transparent 20%),
      radial-gradient(ellipse at 70% 76%,rgba(177,135,238,.92),transparent 38%),
      radial-gradient(ellipse at 34% 72%,rgba(109,224,225,.85),transparent 34%),
      radial-gradient(ellipse at 70% 24%,rgba(248,175,228,.95),transparent 34%),
      linear-gradient(135deg,#a6e7ef 0%,#c7b4f5 42%,#f0b7e6 70%,#a5c9f2 100%);
    box-shadow:
      inset 12px 12px 24px rgba(255,255,255,.85),
      inset -16px -20px 28px rgba(113,105,188,.23),
      0 18px 38px rgba(123,125,202,.22),
      0 0 65px rgba(255,255,255,.72);
    animation: floatOrb 6s ease-in-out infinite, morphOrb 9s ease-in-out infinite;
    transform: rotate(-12deg);
}

.aura-orb:before {
    content: "";
    position: absolute;
    inset: 13px 18px 17px 13px;
    border-radius: inherit;
    border: 2px solid rgba(255,255,255,.48);
    filter: blur(.4px);
}

.aura-orb:after {
    content: "";
    position: absolute;
    width: 75px;
    height: 35px;
    top: 27px;
    left: 30px;
    border-radius: 50%;
    background: rgba(255,255,255,.48);
    filter: blur(13px);
    transform: rotate(-35deg);
}

@keyframes floatOrb {
    0%,100% { transform: translateY(0) rotate(-12deg) scale(1); }
    50% { transform: translateY(-12px) rotate(4deg) scale(1.035); }
}

@keyframes morphOrb {
    0%,100% { border-radius: 44% 56% 52% 48% / 48% 43% 57% 52%; }
    50% { border-radius: 55% 45% 43% 57% / 42% 58% 42% 58%; }
}

.status {
    text-align: center;
    color: #7778a4;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
    margin: 0 0 12px;
}

.status-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #8f8be0;
    margin-right: 8px;
    box-shadow: 0 0 10px rgba(143,139,224,.8);
}

.wave {
    height: 38px;
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 4px;
    margin: 4px auto 16px;
}

.wave i {
    display: block;
    width: 3px;
    height: 10px;
    border-radius: 5px;
    background: #9996e4;
    animation: wave 1s ease-in-out infinite;
}

.wave i:nth-child(2n) { animation-delay: .15s; height: 17px; }
.wave i:nth-child(3n) { animation-delay: .3s; height: 24px; }
.wave i:nth-child(4n) { animation-delay: .08s; height: 14px; }

@keyframes wave {
    0%,100% { transform: scaleY(.55); opacity: .55; }
    50% { transform: scaleY(1.25); opacity: 1; }
}

.glass-card {
    background: rgba(255,255,255,.43);
    border: 1px solid rgba(255,255,255,.82);
    box-shadow: 0 12px 35px rgba(111,113,177,.08);
    backdrop-filter: blur(18px);
    border-radius: 24px;
    padding: 20px;
}

.feature-card {
    min-height: 145px;
    background: rgba(255,255,255,.40);
    border: 1px solid rgba(255,255,255,.82);
    border-radius: 22px;
    padding: 20px 18px;
    box-shadow: 0 10px 28px rgba(111,113,177,.07);
}

.feature-icon {
    width: 38px;
    height: 38px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 14px;
    color: #7775c9;
    background: rgba(255,255,255,.72);
    font-size: 19px;
    margin-bottom: 13px;
}

.feature-title {
    color: #4c4b6b;
    font-weight: 700;
    font-size: 14px;
    margin-bottom: 5px;
}

.feature-copy {
    color: #8585a0;
    font-size: 11px;
    line-height: 1.55;
}

.section-heading {
    color: #555475;
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    font-size: 19px;
    margin: 10px 0 5px;
}

.section-copy {
    color: #8585a0;
    font-size: 12px;
    margin-bottom: 16px;
}

.stButton > button {
    border-radius: 30px !important;
    min-height: 46px;
    border: 1px solid rgba(255,255,255,.85) !important;
    background: linear-gradient(135deg,#aaa8ef,#8986db) !important;
    color: white !important;
    font-weight: 700 !important;
    box-shadow: 0 8px 20px rgba(132,129,211,.23);
    transition: all .2s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 24px rgba(132,129,211,.3);
    border-color: white !important;
}

.stButton > button[kind="secondary"] {
    background: rgba(255,255,255,.52) !important;
    color: #7775b8 !important;
    box-shadow: none;
}

[data-testid="stChatMessage"] {
    background: rgba(255,255,255,.45);
    border: 1px solid rgba(255,255,255,.7);
    border-radius: 18px;
    padding: 12px 15px;
}

[data-testid="stChatInput"] {
    background: rgba(255,255,255,.72);
    border: 1px solid rgba(255,255,255,.9);
    border-radius: 28px;
}

[data-testid="stChatInput"] textarea {
    color: #454465 !important;
}

[data-testid="stAlert"] {
    background: rgba(255,255,255,.52);
    border: 1px solid rgba(255,255,255,.8);
    color: #68688e;
    border-radius: 16px;
}

.st-key-aura_toggle_voice button {
    max-width: 340px;
    min-height: 54px;
    margin: 8px auto 12px;
    display: flex;
    justify-content: center;
    font-size: 15px !important;
    letter-spacing: .2px;
    border: 1px solid rgba(255,255,255,.95) !important;
    background: linear-gradient(135deg,#aaa8ef,#8986db) !important;
    color: white !important;
    box-shadow: 0 10px 25px rgba(132,129,211,.28) !important;
}

.st-key-aura_toggle_voice button:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 28px rgba(132,129,211,.34) !important;
}

/* Hide the WebRTC component iframe visually */

iframe[data-testid="stCustomComponentV1"] {
    position: absolute !important;
    left: -10000px !important;
    top: 0 !important;
    width: 1px !important;
    height: 1px !important;
    min-width: 1px !important;
    min-height: 1px !important;
    max-width: 1px !important;
    max-height: 1px !important;
    border: 0 !important;
    opacity: 0 !important;
    pointer-events: none !important;
}

.footer {
    color: #9999b5;
    font-size: 10px;
    letter-spacing: 2px;
    text-align: center;
    margin-top: 45px;
    padding-bottom: 12px;
}

@media (max-width:700px) {
    .block-container {
        padding: .8rem .8rem 2rem;
    }

    .orb-stage {
        height: 250px;
    }

    .aura-orb {
        width: 165px;
        height: 165px;
    }

    .hero {
        padding-top: 8px;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SHARED HELPERS
# --------------------------------------------------

def go_to(page):

    st.session_state.page = page
    st.rerun()


def drain_events():

    while True:

        try:

            event = bridge.events.get_nowait()

            st.session_state.messages.append(event)

        except queue.Empty:
            break


def render_messages(limit=40):

    drain_events()

    if not st.session_state.messages:

        st.markdown("""
            <div class="glass-card" style="text-align:center;color:#8585a0;">
                Your voice conversation will appear here.<br>
                Start a voice conversation to see your live transcript.
            </div>
        """, unsafe_allow_html=True)

        return

    for message in st.session_state.messages[-limit:]:

        role = message.get("role", "system")

        content = html.escape(
            str(message.get("content", ""))
        )

        if role == "user":

            st.markdown(
                f'<div class="glass-card" style="margin:10px 0 10px 12%;'
                f'background:rgba(255,255,255,.68);">'
                f'<div style="font-size:10px;letter-spacing:1.5px;color:#8885d4;'
                f'font-weight:700;margin-bottom:6px;">YOU</div>'
                f'{content}</div>',
                unsafe_allow_html=True,
            )

        elif role == "assistant":

            st.markdown(
                f'<div class="glass-card" style="margin:10px 12% 10px 0;">'
                f'<div style="font-size:10px;letter-spacing:1.5px;color:#8885d4;'
                f'font-weight:700;margin-bottom:6px;">AURA</div>'
                f'{content}</div>',
                unsafe_allow_html=True,
            )

        else:

            st.caption(content)


def render_footer():

    st.markdown(
        '<div class="footer">AURA AI &nbsp;·&nbsp; YOUR PERSONAL AI COMPANION</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# SMART CHAT ENGINE
# --------------------------------------------------

def get_smart_chat_response():

    client = get_gemini_client()

    # Convert chat history into Gemini conversation format.
    contents = []

    for message in st.session_state.chat_messages:

        if message["role"] == "user":

            contents.append({
                "role": "user",
                "parts": [
                    {"text": message["content"]}
                ],
            })

        elif message["role"] == "assistant":

            contents.append({
                "role": "model",
                "parts": [
                    {"text": message["content"]}
                ],
            })

    response = client.models.generate_content(
        model=SMART_CHAT_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SMART_CHAT_INSTRUCTION,
            temperature=0.7,
            max_output_tokens=2048,
        ),
    )

    if not response.text:
        return "I couldn't generate a response. Please try again."

    return response.text.strip()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="brand">AURA</div>'
        '<div class="brand-subtitle">YOUR AI COMPANION</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="side-caption">YOUR SPACE</div>',
        unsafe_allow_html=True,
    )

    if st.button(
        "⌂   Home",
        use_container_width=True,
        type="secondary" if st.session_state.page != "Home" else "primary",
    ):
        go_to("Home")

    if st.button(
        "◉   Voice chat",
        use_container_width=True,
        type="secondary" if st.session_state.page != "Voice" else "primary",
    ):
        go_to("Voice")

    if st.button(
        "☷   Smart chat",
        use_container_width=True,
        type="secondary" if st.session_state.page != "Chat" else "primary",
    ):
        go_to("Chat")

    st.markdown(
        '<div class="side-caption">CONVERSATION</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        f"Conversation {st.session_state.conversation_count}"
    )

    if st.button(
        "＋   New conversation",
        use_container_width=True,
        type="secondary",
    ):

        # Stop the voice engine if it is active.
        st.session_state.voice_requested = False
        bridge.stop()

        # Clear voice and text conversations separately.
        st.session_state.messages = []
        st.session_state.chat_messages = []

        while True:

            try:
                bridge.events.get_nowait()

            except queue.Empty:
                break

        while True:

            try:
                bridge.input_queue.get_nowait()

            except queue.Empty:
                break

        st.session_state.conversation_count += 1

        go_to("Home")

    st.markdown(
        '<div class="side-caption">ABOUT AURA</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="side-note">A calm space to think out loud, ask questions, '
        'and explore ideas with your real-time AI companion.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown(
        '<div class="side-note"><b style="color:#8582ce;">GEMINI POWERED</b><br>'
        'Voice and text intelligence.</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# TOP BAR
# --------------------------------------------------

st.markdown("""
<div class="topbar">
  <div class="top-brand">✦ AURA</div>
  <div class="top-pill">YOUR PERSONAL AI COMPANION</div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HOME SCREEN
# --------------------------------------------------

if st.session_state.page == "Home":

    st.markdown("""
    <div class="hero">
      <div class="eyebrow">A LITTLE SPACE, JUST FOR YOU</div>
      <h1>Hi there, <span>beautiful mind.</span></h1>
      <p>Ask anything, share a thought, or simply talk. Your AI companion is always ready to listen.</p>
    </div>

    <div class="orb-stage">
      <div class="orb-halo"></div>
      <div class="aura-orb"></div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="medium")

    with col1:

        st.markdown("""
        <div class="feature-card">
          <div class="feature-icon">◉</div>
          <div class="feature-title">Voice chat with AI</div>
          <div class="feature-copy">Speak naturally and hear AURA respond in real time.</div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Open voice chat  →",
            key="home_voice",
            use_container_width=True,
        ):
            go_to("Voice")

    with col2:

        st.markdown("""
        <div class="feature-card">
          <div class="feature-icon">☷</div>
          <div class="feature-title">Smart chat</div>
          <div class="feature-copy">Type messages and have a text conversation with AURA.</div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Open smart chat  →",
            key="home_chat",
            use_container_width=True,
        ):
            go_to("Chat")

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(
            '<div class="feature-card"><div class="feature-icon">✧</div>'
            '<div class="feature-title">A personal space</div>'
            '<div class="feature-copy">A friendly companion for everyday curiosity.</div></div>',
            unsafe_allow_html=True,
        )

    with c2:

        st.markdown(
            '<div class="feature-card"><div class="feature-icon">ϟ</div>'
            '<div class="feature-title">Real-time replies</div>'
            '<div class="feature-copy">Powered by Gemini Live voice intelligence.</div></div>',
            unsafe_allow_html=True,
        )

    with c3:

        st.markdown(
            '<div class="feature-card"><div class="feature-icon">♡</div>'
            '<div class="feature-title">Natural conversations</div>'
            '<div class="feature-copy">Talk freely or type your thoughts.</div></div>',
            unsafe_allow_html=True,
        )

    render_footer()


# --------------------------------------------------
# VOICE CHAT SCREEN
# --------------------------------------------------

elif st.session_state.page == "Voice":

    st.markdown("""
    <div class="hero">
      <div class="eyebrow">AURA VOICE EXPERIENCE</div>
      <h1>Voice <span>chat</span></h1>
      <p>Speak your thoughts freely. AURA is listening whenever you're ready.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="orb-stage">'
        '<div class="orb-halo"></div>'
        '<div class="aura-orb"></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    voice_button_label = (
        "✦  End conversation"
        if st.session_state.voice_requested
        else "✦  Start conversation"
    )

    if st.button(
        voice_button_label,
        key="aura_toggle_voice",
        use_container_width=True,
    ):

        st.session_state.voice_requested = (
            not st.session_state.voice_requested
        )

    if st.session_state.voice_requested and not bridge.is_running:
        bridge.start()

    elif not st.session_state.voice_requested and bridge.is_running:
        bridge.stop()

    webrtc_ctx = webrtc_streamer(
        key="aura_voice_connection",
        mode=WebRtcMode.SENDRECV,
        desired_playing_state=st.session_state.voice_requested,
        media_toggle_controls=False,
        media_stream_constraints={
            "audio": True,
            "video": False,
        },
        sink_audio_track=audio_input,
        source_audio_track=audio_output.track,
        on_change=on_webrtc_change,
    )

    is_active = webrtc_ctx.state.playing

    if is_active:

        st.markdown(
            '<div class="status">'
            '<span class="status-dot"></span>AURA IS LISTENING'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="wave">'
            + ''.join('<i></i>' for _ in range(19))
            + '</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            "Speak naturally into your microphone. "
            "AURA's spoken response will play through your selected browser speakers."
        )

    else:

        st.markdown(
            '<div class="status">READY WHEN YOU ARE</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            "Press Start conversation above and allow microphone access."
        )

    st.markdown(
        '<div class="section-heading">Live conversation</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-copy">'
        'Your spoken words and AURA’s replies appear here.'
        '</div>',
        unsafe_allow_html=True,
    )

    @st.fragment(run_every="1s")
    def live_voice_transcript():
        render_messages(limit=30)

    live_voice_transcript()

    render_footer()


# --------------------------------------------------
# SMART CHAT SCREEN
# --------------------------------------------------

elif st.session_state.page == "Chat":

    st.markdown("""
    <div class="hero">
      <div class="eyebrow">YOUR TEXT CONVERSATION</div>
      <h1>Smart <span>chat</span></h1>
      <p>Ask questions, share ideas, and have a conversation with AURA.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Header and clear button.
    chat_header, clear_column = st.columns([5, 1])

    with chat_header:

        st.markdown(
            '<div class="section-heading">Chat with AURA</div>'
            '<div class="section-copy">Your messages stay in this text conversation.</div>',
            unsafe_allow_html=True,
        )

    with clear_column:

        if st.button(
            "Clear",
            key="clear_smart_chat",
            type="secondary",
            use_container_width=True,
        ):

            st.session_state.chat_messages = []
            st.rerun()

    # Welcome screen.
    if not st.session_state.chat_messages:

        st.markdown("""
        <div class="glass-card" style="text-align:center;margin:20px 0;">
            <div style="font-size:34px;margin-bottom:10px;">✦</div>
            <div style="font-size:19px;font-weight:700;color:#555475;">
                Hello! I'm AURA.
            </div>
            <div style="font-size:13px;color:#8585a0;margin-top:8px;">
                What would you like to talk about today?
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Text input.
    user_prompt = st.chat_input(
        "Message AURA...",
        key="smart_chat_input",
    )

    # Process the new message.
    if user_prompt:

        st.session_state.chat_messages.append({
            "role": "user",
            "content": user_prompt,
        })

        try:

            with st.spinner("AURA is thinking..."):

                assistant_response = get_smart_chat_response()

            st.session_state.chat_messages.append({
                "role": "assistant",
                "content": assistant_response,
            })

        except Exception as error:

            print(
                "SMART CHAT ERROR:",
                repr(error),
                flush=True,
            )

            st.error(
                "AURA couldn't respond. Please check your Gemini API connection and try again."
            )

    # Display chat history.
    for message in st.session_state.chat_messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    render_footer()
