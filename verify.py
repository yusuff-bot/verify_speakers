import sys
import os
import argparse
import numpy as np
import gradio as gr
from pathlib import Path
from resemblyzer import VoiceEncoder, preprocess_wav

# ── Setup ────────────────────────────────────────────────────────────────────
class SpeakerVerifier:
    def __init__(self):
        self._encoder = None

    @property
    def encoder(self):
        if self._encoder is None:
            print("🕒 Loading Voice AI (this takes a moment)...")
            self._encoder = VoiceEncoder()
            print("✅ Voice AI Ready.")
        return self._encoder

    def get_similarity(self, audio_path1, audio_path2):
        """Compute cosine similarity between two audio files."""
        try:
            # 1. Load and process
            wav1 = preprocess_wav(Path(audio_path1))
            wav2 = preprocess_wav(Path(audio_path2))
            
            # 2. Extract fingerprints
            embed1 = self.encoder.embed_utterance(wav1)
            embed2 = self.encoder.embed_utterance(wav2)
            
            # 3. Compare fingerprints
            similarity = np.dot(embed1, embed2)
            return float(similarity)
        except Exception as e:
            raise RuntimeError(f"Could not process audio: {str(e)}")

verifier = SpeakerVerifier()

# ── Unified Logic ────────────────────────────────────────────────────────────
def run_comparison(audio1, audio2, threshold=0.75):
    if not audio1 or not audio2:
        return "Please upload both files.", 0, "Error"
    
    try:
        score = verifier.get_similarity(audio1, audio2)
        match = score >= threshold
        
        # UI Styling
        color = "#00ff88" if match else "#ff4444"
        verdict = "MATCH FOUND" if match else "NO MATCH"
        icon = "✔" if match else "✘"
        
        html_result = f"""
        <div style="background: rgba(255,255,255,0.05); padding: 30px; border-radius: 20px; border: 2px solid {color}; text-align: center;">
            <h1 style="color: {color}; margin: 0; font-size: 3em;">{icon} {verdict}</h1>
            <p style="font-size: 1.5em; margin: 10px 0;">Similarity: <b>{score:.2%}</b></p>
            <div style="width: 100%; height: 10px; background: #333; border-radius: 5px; overflow: hidden;">
                <div style="width: {score*100}%; height: 100%; background: {color}; transition: width 0.5s;"></div>
            </div>
        </div>
        """
        return html_result
    except Exception as e:
        return f"<div style='color: red;'>Error: {str(e)}</div>"

# ── Visual UI ────────────────────────────────────────────────────────────────
def launch_web_ui():
    theme = gr.themes.Soft(
        primary_hue="cyan",
        secondary_hue="blue",
        neutral_hue="slate",
    ).set(
        body_background_fill="*neutral_950",
        block_background_fill="*neutral_900",
        block_border_width="1px",
    )

    with gr.Blocks(theme=theme, title="VoiceID - Speaker Verification") as ui:
        gr.Markdown("# 🎙️ VoiceID\n### Precise Speaker Verification using Deep Learning")
        
        with gr.Row():
            in1 = gr.Audio(label="Speaker A", type="filepath")
            in2 = gr.Audio(label="Speaker B", type="filepath")
            
        with gr.Row():
            thresh = gr.Slider(0.5, 0.95, value=0.75, label="Tolerance (Higher = Stricter)")
            btn = gr.Button("🔍 Verify Speakers", variant="primary")
            
        output = gr.HTML()
        
        btn.click(run_comparison, [in1, in2, thresh], output)
        
        gr.Markdown("---")
        gr.Markdown("💡 **Tip:** Clear recordings (at least 2s) work best. Noise may reduce accuracy.")

    ui.launch(share=False)

# ── CLI Interface ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speaker Verification Tool")
    parser.add_argument("file1", nargs="?", help="First audio file")
    parser.add_argument("file2", nargs="?", help="Second audio file")
    args = parser.parse_args()

    if args.file1 and args.file2:
        # CLI Mode
        try:
            score = verifier.get_similarity(args.file1, args.file2)
            print(f"\nSimilarity Score: {score:.4f}")
            print("SAME SPEAKER" if score >= 0.75 else "DIFFERENT SPEAKERS")
        except Exception as e:
            print(f"Error: {e}")
    else:
        # UI Mode
        print("Launching Web Interface...")
        launch_web_ui()
