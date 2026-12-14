import wave
from pathlib import Path

gd = Path("gamedata")
sfx_dir = Path("extracted_data/audio/sfx")
sfx_dir.mkdir(parents=True, exist_ok=True)

wav_count = 0
for snd in sorted(gd.glob("SOUND*.SND")):
    data = snd.read_bytes()
    if snd.name == "SOUND00.SND":
        # PC Speaker frequency table (skip for raw PCM pass)
        continue
    # Skip 2-byte 0x0000 header -> raw 8-bit unsigned PCM at 11025 Hz
    pcm = data[2:] if data[:2] == b"\x00\x00" else data
    out_wav = sfx_dir / f"{snd.stem}.wav"
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(11025)
        wf.writeframes(pcm)
    wav_count += 1

print(f"Exported {wav_count} WAV sound effects -> {sfx_dir}")