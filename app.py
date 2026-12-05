import streamlit as st
import numpy as np
import soundfile as sf
import noisereduce as nr
import io
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------------
# PAGE SETTINGS
# ----------------------------------

st.set_page_config(
    page_title="Audio Noise Removal Studio",
    page_icon="🎧",
    layout="wide"
)

st.title("🎧 Audio Noise Removal Studio")
st.write("Audio Processing and Noise Analysis")
st.divider()


# ----------------------------------
# AUDIO ANALYSIS FUNCTION
# ----------------------------------

def analyze_audio(audio, sr):

    rms = np.sqrt(np.mean(audio ** 2))
    peak = np.max(np.abs(audio))

    rms_db = 20 * np.log10(rms + 1e-10)
    peak_db = 20 * np.log10(peak + 1e-10)

    frame_size = int(sr * 0.25)
    frame_levels = []

    for i in range(0, len(audio) - frame_size, frame_size):

        frame = audio[i:i + frame_size]

        frame_rms = np.sqrt(np.mean(frame ** 2))

        frame_levels.append(frame_rms)

    if frame_levels:

        noise_estimate = np.percentile(
            frame_levels, 20
        )

    else:

        noise_estimate = rms

    noise_db = 20 * np.log10(
        noise_estimate + 1e-10
    )

    estimated_snr = 20 * np.log10(
        (rms + 1e-10) /
        (noise_estimate + 1e-10)
    )

    return rms_db, peak_db, noise_db, estimated_snr


# ----------------------------------
# WAVEFORM PLOT FUNCTION
# ----------------------------------

def show_waveform(audio, title, sr):

    time_axis = np.arange(len(audio[::100])) * 100 / sr

    fig, ax = plt.subplots(figsize=(10, 3))

    ax.plot(time_axis, audio[::100])

    ax.set_title(title)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(True)

    st.pyplot(fig)

    plt.close(fig)


# ----------------------------------
# AUDIO UPLOAD
# ----------------------------------

uploaded_file = st.file_uploader(
    "Upload Your Audio File",
    type=["wav"]
)


if uploaded_file is not None:

    try:

        audio, sr = sf.read(
            io.BytesIO(uploaded_file.getvalue())
        )

        # Convert stereo audio to mono

        if audio.ndim == 2:

            audio = np.mean(audio, axis=1)

        audio = audio.astype(np.float32)

        # Check audio file

        if len(audio) == 0:

            st.error("The uploaded audio file is empty.")

            st.stop()

        duration = len(audio) / sr

        # ----------------------------------
        # AUDIO INFORMATION
        # ----------------------------------

        st.subheader("📁 Audio Information")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Duration",
            f"{duration:.2f} sec"
        )

        c2.metric(
            "Sample Rate",
            f"{sr} Hz"
        )

        c3.metric(
            "File Size",
            f"{uploaded_file.size / 1024:.2f} KB"
        )

        st.divider()

        # ----------------------------------
        # ORIGINAL AUDIO
        # ----------------------------------

        st.subheader("🔊 Original Audio")

        st.audio(
            uploaded_file.getvalue(),
            format="audio/wav"
        )

        # ----------------------------------
        # ORIGINAL WAVEFORM
        # ----------------------------------

        st.subheader("📊 Original Audio Waveform")

        show_waveform(
            audio,
            "Original Audio Waveform",
            sr
        )

        # ----------------------------------
        # ORIGINAL AUDIO ANALYSIS
        # ----------------------------------

        original_rms, original_peak, original_noise, original_snr = analyze_audio(
            audio, sr
        )

        st.subheader("📈 Original Audio Analysis")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "RMS Level",
            f"{original_rms:.2f} dBFS"
        )

        c2.metric(
            "Peak Level",
            f"{original_peak:.2f} dBFS"
        )

        c3.metric(
            "Estimated Noise Floor",
            f"{original_noise:.2f} dBFS"
        )

        c4.metric(
            "Estimated SNR",
            f"{original_snr:.2f} dB"
        )

        st.caption(
            "Note: Noise floor and SNR values are approximate estimates."
        )

        st.divider()

        # ----------------------------------
        # NOISE REDUCTION SETTINGS
        # ----------------------------------

        st.subheader("⚙️ Noise Reduction Settings")

        strength = st.slider(
            "Noise Reduction Strength",
            min_value=0.1,
            max_value=1.0,
            value=0.8,
            step=0.1
        )

        st.write(
            f"Selected Noise Reduction Strength: {strength}"
        )

        # ----------------------------------
        # PROCESS AUDIO
        # ----------------------------------

        if st.button("🚀 Remove Background Noise"):

            with st.spinner("Processing Audio..."):

                try:

                    # Traditional Noise Reduction

                    cleaned = nr.reduce_noise(
                        y=audio,
                        sr=sr,
                        prop_decrease=strength
                    )

                    cleaned = np.asarray(
                        cleaned,
                        dtype=np.float32
                    )

                    # Create WAV file

                    cleaned_buffer = io.BytesIO()

                    sf.write(
                        cleaned_buffer,
                        cleaned,
                        sr,
                        format="WAV"
                    )

                    cleaned_bytes = cleaned_buffer.getvalue()

                    st.success(
                        "Noise Reduction Completed Successfully!"
                    )

                    # ----------------------------------
                    # CLEANED AUDIO
                    # ----------------------------------

                    st.subheader("🔊 Cleaned Audio")

                    st.audio(
                        cleaned_bytes,
                        format="audio/wav"
                    )

                    st.divider()

                    # ----------------------------------
                    # CLEANED AUDIO ANALYSIS
                    # ----------------------------------

                    clean_rms, clean_peak, clean_noise, clean_snr = analyze_audio(
                        cleaned, sr
                    )

                    st.subheader("📊 Before and After Analysis")

                    col1, col2 = st.columns(2)

                    with col1:

                        st.markdown("### Original Audio")

                        st.metric(
                            "RMS Level",
                            f"{original_rms:.2f} dBFS"
                        )

                        st.metric(
                            "Estimated Noise Floor",
                            f"{original_noise:.2f} dBFS"
                        )

                        st.metric(
                            "Estimated SNR",
                            f"{original_snr:.2f} dB"
                        )

                    with col2:

                        st.markdown("### Cleaned Audio")

                        st.metric(
                            "RMS Level",
                            f"{clean_rms:.2f} dBFS"
                        )

                        st.metric(
                            "Estimated Noise Floor",
                            f"{clean_noise:.2f} dBFS"
                        )

                        st.metric(
                            "Estimated SNR",
                            f"{clean_snr:.2f} dB"
                        )

                    st.divider()

                    # ----------------------------------
                    # WAVEFORM COMPARISON
                    # ----------------------------------

                    st.subheader("📉 Waveform Comparison")

                    fig, ax = plt.subplots(figsize=(12, 4))

                    ax.plot(
                        audio[::100],
                        label="Original Audio"
                    )

                    ax.plot(
                        cleaned[::100],
                        label="Cleaned Audio",
                        alpha=0.7
                    )

                    ax.set_title(
                        "Original vs Cleaned Audio"
                    )

                    ax.set_xlabel("Time Samples")
                    ax.set_ylabel("Amplitude")

                    ax.legend()
                    ax.grid(True)

                    st.pyplot(fig)

                    plt.close(fig)

                    st.divider()

                    # ----------------------------------
                    # FREQUENCY SPECTRUM ANALYSIS
                    # ----------------------------------

                    st.subheader("📊 Frequency Spectrum Analysis")

                    frequencies = np.fft.rfftfreq(
                        len(audio),
                        1 / sr
                    )

                    original_fft = np.abs(
                        np.fft.rfft(audio)
                    )

                    cleaned_fft = np.abs(
                        np.fft.rfft(cleaned)
                    )

                    fig, ax = plt.subplots(figsize=(12, 4))

                    ax.plot(
                        frequencies,
                        20 * np.log10(original_fft + 1e-10),
                        label="Original Audio"
                    )

                    ax.plot(
                        frequencies,
                        20 * np.log10(cleaned_fft + 1e-10),
                        label="Cleaned Audio"
                    )

                    ax.set_xlabel("Frequency (Hz)")
                    ax.set_ylabel("Magnitude (dB)")

                    ax.set_title(
                        "Frequency Spectrum Comparison"
                    )

                    ax.set_xlim(0, sr / 2)

                    ax.legend()
                    ax.grid(True)

                    st.pyplot(fig)

                    plt.close(fig)

                    st.divider()

                    # ----------------------------------
                    # DOWNLOAD CLEANED AUDIO
                    # ----------------------------------

                    st.subheader("⬇️ Download Cleaned Audio")

                    st.download_button(
                        label="Download Cleaned WAV File",
                        data=cleaned_bytes,
                        file_name="cleaned_audio.wav",
                        mime="audio/wav"
                    )

                except Exception as e:

                    st.error(
                        f"Audio Processing Error: {e}"
                    )

    except Exception as e:

        st.error(
            f"Unable to Read Audio File: {e}"
        )


# ----------------------------------
# FOOTER
# ----------------------------------

st.divider()

st.caption(
    "Audio Noise Removal Studio | Version 4.0 | Digital Signal Processing Project"
)