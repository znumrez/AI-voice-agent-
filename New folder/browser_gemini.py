
import streamlit as st
import av
import queue

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode
)

# Store audio conversion information safely
audio_info = queue.Queue()


def audio_frame_callback(frame: av.AudioFrame):

    try:
        # Convert browser audio to Gemini format
        resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=16000
        )

        converted_frames = resampler.resample(frame)

        for converted_frame in converted_frames:

            audio_bytes = converted_frame.to_ndarray().tobytes()

            audio_info.put({
                "original_rate": frame.sample_rate,
                "converted_rate": converted_frame.sample_rate,
                "format": converted_frame.format.name,
                "channels": len(converted_frame.layout.channels),
                "bytes": len(audio_bytes)
            })

    except Exception as error:
        audio_info.put({"error": str(error)})

    return frame


st.set_page_config(
    page_title="AURA Audio Conversion Test",
    page_icon="🎙️"
)

st.title("AURA - Audio Conversion Test")

st.write(
    "Speak into your microphone to test "
    "browser audio conversion."
)

ctx = webrtc_streamer(
    key="aura-audio-conversion-v2",
    mode=WebRtcMode.SENDRECV,
    audio_frame_callback=audio_frame_callback,
    media_stream_constraints={
        "audio": True,
        "video": False
    },
    sendback_audio=False,
    rtc_configuration={
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    }
)

if ctx.state.playing:
    st.success("Microphone connection active!")

    if not audio_info.empty():

        info = audio_info.get()

        if "error" in info:
            st.error(info["error"])

        else:
            st.subheader("Audio conversion details")

            st.write("Original sample rate:", info["original_rate"])
            st.write("Converted sample rate:", info["converted_rate"])
            st.write("Audio format:", info["format"])
            st.write("Channels:", info["channels"])
            st.write("Audio bytes:", info["bytes"])

            if (
                info["converted_rate"] == 16000
                and info["format"] == "s16"
                and info["channels"] == 1
            ):
                st.success("Audio conversion successful!")

else:
    st.info("Click START and allow microphone access.")
