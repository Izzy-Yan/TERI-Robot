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

TERI’s procedural mouth retains the existing speech animation: decoded gTTS
sound is measured in 40 ms windows before playback, and the mouth closes for
quiet portions and at the end. This is volume-based, not phoneme lip-sync;
mixer/display latency and quiet speech can affect timing.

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

### Procedural face preview and gaze

The face keeps TERI’s cyan eyes and mouth on a dark background, with a subtle
bezel, layered cyan accents, expressive brows, independent pupils, occasional
blinks, and small idle gaze shifts. Pygame draws simple shapes directly at
display size at 30 FPS, with a centered,
aspect-preserving layout and sleep brightness. Existing face images remain in
the repository but are no longer used by the active face displays.

On the Pi (or another machine with Pygame installed), run this without robot
hardware, a microphone, gTTS, or network access:

```bash
source ~/teri_env/bin/activate
cd ~/TERI-Robot/TERI
python preview_face.py
```

The preview automatically cycles every four seconds through neutral, curious,
smirking, and eye-roll expressions; the current expression appears in the
window title. The eye roll runs once and then returns to the gaze target.

Use arrow keys to move the gaze; `1`, `2`, and `3` select the left eye, right
eye, or both. Press `R` to restore idle motion, space to toggle the mouth, and
Escape to quit. Resize the window to check scaling. To play a local sound and
preview its audio-driven mouth, use `python preview_face.py --audio /path/to/voice.wav`
(or another format supported by the installed Pygame mixer). With `--audio`,
the mouth follows the sound instead of the space key. The preview does not
need a wake word or Groq. Test the full robot separately with the normal launch
instructions, including speaking, pauses, sleep brightness, mode controls,
listening, and thinking indicators.

A future tracking worker can use the shared controller without touching Pygame:

```python
from robot_face import face_animator
face_animator.set_gaze(0.5, -0.2, eye="both")  # left, right, or both
face_animator.set_gaze(-0.4, 0.1, eye="left")
face_animator.clear_gaze()  # resume idle for both eyes
face_animator.set_expression("curious")  # neutral, curious, smirking, eye-roll
face_animator.set_expression("smirking")
```

Coordinates are normalized, with negative x to the left and negative y up;
out-of-range vectors are clamped. The calls are thread-safe and gaze eases to
the target. `clear_gaze(eye="left")` releases just one eye. No camera tracking
is connected or implemented. Expression selection is also manual: conversations
do not currently choose expressions. The one-shot `eye-roll` temporarily controls
both pupils, then returns them to their stored targets; switch to another
expression and back to replay it. Speech still controls the open mouth in every
expression, while brows remain expressive. The glow uses a few layered shapes,
not a blur or per-frame full-screen effect.
