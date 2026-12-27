# TERI-Robot
TERI (Technological Exploration of Robotic Intelligence) is a low-cost AI-powered personal assistant robot built on a Raspberry Pi. TERI can recognize faces, respond to voice commands, learn new information, and interact with users through a dynamic visual display and natural conversation.

## local-wake voice setup on Raspberry Pi

The launch script runs `TERI/teri_brain.py`; `TERI/main.py` is the alternate entry point. Both use local-wake to compare microphone audio with recorded wake-phrase examples. Wake detection is local and needs no wake-word training or subscription. Existing Google speech recognition, gTTS speech output, and the Groq conversation fallback still require network access.

The defaults match the standalone Pi test: reference recordings in `~/teri-wake-reference`, distance threshold `0.1`, one-second buffer, and a 0.25-second sliding step. Configure the first three using `TERI_WAKEWORD_REFERENCE_DIR`, `TERI_WAKEWORD_THRESHOLD`, and `TERI_WAKEWORD_BUFFER_SECONDS`. The threshold is a distance: values below it trigger detection, so increasing it generally makes detection more sensitive. Buffer length must be at least 0.775 seconds. A previously exported `TERI_WAKEWORD_THRESHOLD` from openWakeWord will override the new default; unset it or set it explicitly to `0.1`.

These steps assume 64-bit Raspberry Pi OS, Python 3.11, and the existing `~/teri_env` containing TERI's other application and hardware dependencies. The Pi's tested environment uses `local-wake==0.1.2` and `torch==2.8.0+cpu`; a newer installed torch version was missing `torch.jit.load`. Keep the known-working versions and verify them before changing dependencies:

```bash
source ~/teri_env/bin/activate
python -c 'import importlib.metadata as m, torch; print("local-wake:", m.version("local-wake")); print("torch:", torch.__version__); print("torch.jit.load:", callable(getattr(torch.jit, "load", None)))'
```

If local-wake is absent, follow the [local-wake installation instructions](https://github.com/st-matskevich/local-wake#installation) in this environment, taking care that pip does not replace the working torch build. Audio packages need PortAudio (`libportaudio2`) and libsndfile. Installing dependencies may require internet; the existing Pi environment has already been tested by the user.

### Record and test the wake phrase

Stop TERI first so the microphone is free. The four tested recordings can be reused without retraining. To record a new set with local-wake:

```bash
source ~/teri_env/bin/activate
mkdir -p ~/teri-wake-reference
lwake record ~/teri-wake-reference/sample-1.wav
lwake record ~/teri-wake-reference/sample-2.wav
lwake record ~/teri-wake-reference/sample-3.wav
lwake record ~/teri-wake-reference/sample-4.wav
```

Say “Hey Teri” once during each three-second recording. Play the files back, for example with `aplay ~/teri-wake-reference/sample-1.wav`, and confirm automatic silence trimming did not cut off the phrase. These recordings contain your voice; keep them private as appropriate. A standalone check with the tested settings is:

```bash
lwake listen ~/teri-wake-reference 0.1 --buffer-size 1.0 --debug
```

Stop the standalone listener with Ctrl+C before starting TERI. To test the integrated application after deploying the current code to the Pi:

```bash
source ~/teri_env/bin/activate
export TERI_WAKEWORD_REFERENCE_DIR="$HOME/teri-wake-reference"
export TERI_WAKEWORD_THRESHOLD=0.1
export TERI_WAKEWORD_BUFFER_SECONDS=1.0
cd ~/TERI-Robot/TERI
python teri_brain.py
```

Alternatively run `./start_teri.sh` from the same directory for the normal two-process launch (it also expects `~/teri_vision_env`), or `python main.py` for the alternate entry point. Say “Hey Teri,” wait for “Yes?” and the listening log, then say “what time is it.” Confirm the response and animation, then repeat to verify the wake microphone reopens. Check ordinary conversation, silence, and speaker output for false triggers, and try the intended speakers and distances. A higher distance threshold can increase both detections and false triggers; test adjustments in the actual room.

TERI reads 16 kHz, mono, 16-bit microphone audio and converts it to float samples for local-wake. It closes the wake stream before speech recognition opens the default microphone, and resets its detection window before reopening. The standalone detector worked on the Pi; the integrated code must also be tested there. The wake worker waits for any active voice interaction during shutdown.

### Groq conversation setup

Built-in commands still run first. If no command matches, TERI asks Groq for a brief conversational answer using `openai/gpt-oss-20b` by default. It uses the Groq account's free plan if your account is on that plan; model availability and quotas can change. Check [Groq's model list](https://console.groq.com/docs/models) and [free-plan rate limits](https://console.groq.com/docs/rate-limits). An account and API key are required; the key is not stored in the repository.

On the Pi, install the SDK into the same environment used by the brain:

```bash
source ~/teri_env/bin/activate
python -m pip install groq
```

In the same terminal where you will launch TERI, enter the key without displaying it or placing it in shell history:

```bash
read -rs -p "Groq API key: " GROQ_API_KEY
printf '\n'
export GROQ_API_KEY
```

Optionally select another model available to your Groq account:

```bash
export TERI_GROQ_MODEL="openai/gpt-oss-20b"
```

Launch `python teri_brain.py` or `./start_teri.sh` from the `TERI` directory in that same terminal so the process inherits the environment. A new shell or service must be configured separately to provide the key securely. Do not place it in source files or tracked configuration.

To test, say “Hey Teri”, wait for the listening prompt, and ask a question that does not match a built-in command, such as “Explain how the moon formed.” Check for a spoken answer and normal animations. Ask for the time to confirm built-in commands still work. For a missing-key check, temporarily run TERI from a shell with `GROQ_API_KEY` unset and ask a non-built-in question; TERI should say its conversation service needs setup. Missing keys, unavailable services, and rate limits produce spoken fallback messages. Requests use a 15-second SDK timeout and do not automatically retry, but other speech and network calls have their own behavior.

### Shutdown and historical backup

On exit, both active entry points stop accepting wake words and wait for an active voice interaction and the audio worker to finish before closing Pygame. The alternate `main.py` also waits for its asynchronous speech prompts. Microphone capture normally has listening limits, but speech synthesis, recognition, command handling, device reads, and other external calls cannot always be interrupted safely. If one does not return, graceful shutdown can wait indefinitely and logs a waiting message every five seconds; forcibly terminating the process cannot guarantee application-level cleanup. The sleep-mode alarm has its own background thread and is outside the wake-worker shutdown coordination.

`TERI/teri_brain_backup.py` is a historical backup, not the active launch-script entry point. It still expects the removed Porcupine interface in `audio_module.py` and cannot run unchanged with the current local-wake audio module. The launch script uses `teri_brain.py`.

### Speech-driven mouth animation

TERI uses its existing `open.png` and `closed.png` poses. The decoded gTTS
sound is measured in 40 ms windows before playback; the display follows those
levels and closes for quiet portions and at the end. This is volume-based, not
phoneme lip-sync, and mixer/display latency and quiet speech can affect timing.
The two images cannot show intermediate mouth shapes. For a smoother result,
provide matching half-open and other mouth-shape artwork with the same canvas,
eyes, colors, and alignment as the existing 1360 × 588 images.

On the Pi, launch TERI using the normal instructions above, then watch the
startup announcement and ask a question that produces a longer response. Listen
for pauses and check that the mouth closes during them and after playback. Try
both a built-in command and a Groq conversation, then repeat the wake phrase to
check normal operation. `python main.py` exercises the alternate entry point.
gTTS requires network access. This change needs no new package: the analysis
runs once per utterance on the already-decoded mixer samples. If analysis fails,
speech still plays and the mouth stays closed; check the Teri.TTS logs. Timing
and thresholds have not yet been calibrated on the Pi's actual display and
speaker setup.

Run the hardware-free checks from the repository root with:

```bash
python -m unittest discover -s tests
```
