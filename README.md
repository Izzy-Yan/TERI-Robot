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

### Follow-up conversation and temporary context

After the wake phrase TERI says “Yes?” and listens once. If her spoken answer
contains a question, she opens another listening window without requiring the
wake phrase, for up to three follow-ups. Say “that’s all”, “nothing else”,
“no thanks”, or “goodbye” in a listening window to finish. An initial command
that times out or is not understood gets a brief apology. A follow-up with no
understood reply returns quietly to wake-word listening. Face enrollment and
place naming already have their own prompts; the same end phrases cancel those
prompts before a name is saved.

The first listening window waits up to four seconds for speech to begin. After
a follow-up question, the wait is ten seconds from when the microphone has
opened, calibration has finished, and the listening indicator turns on. One
monotonic deadline covers the full follow-up: an unrecognized noise trigger or
an early SpeechRecognition timeout is retried within the remaining time rather
than restarting it. Each capture lasts at most ten seconds after speech begins.
During transcription the microphone is closed and the indicator goes off; a
retry reopens it without repeating calibration. Transcription time counts
against the original follow-up deadline and can itself block beyond it.
The brighter eyes and listening indicator are active during capture, not
calibration or cloud transcription. While Groq is responding or face samples
are being collected, a subtle upward glance, raised brows, and squint indicate thinking; the pose varies between
requests. Explicit future gaze targets take precedence over the thinking gaze.
Built-in commands still run first. The assistant favors concise answers, with
more detail when a story or longer explanation is requested; the provider's
output limit still bounds the response.

The last three completed user/TERI exchanges within the current wake interaction
are kept in memory, capped at 1,200 characters per turn, and sent to Groq with
follow-up requests. They are cleared when that interaction ends: after an answer
without a question, silence, cancellation, failure, the follow-up limit, or
shutdown. A new wake phrase starts fresh. This feature does not write history to
disk; existing logs and the speech and Groq services have their own handling of
the audio and text. No interruption while TERI speaks is supported.

On the Pi, try asking a non-built-in question that encourages TERI to ask you a
question, wait for the bright listening eyes, and answer without saying the wake
phrase. Try “that’s all”, silence, an unrecognized phrase, then a new wake word.
From the repository root, run the following on the Pi to exercise its installed
SpeechRecognition library with synthetic input as well as the other handoff
checks; this is not a live microphone test. The listening-loop tests were also
run with SpeechRecognition 3.14.2 using synthetic buffers:

```bash
python -m unittest discover -s tests -p test_wakeword.py
```

Check the thinking and listening indicators, a built-in command, and shutdown
during a listening window. The capture-start timeout does not bound device or
cloud-service delays; test the speaker/microphone handoff and timing on the Pi.
If replies still fail, collect the `Teri.Conversation` and `Teri.Audio` logs
around a single attempt, including microphone-open, calibration, ready, capture,
recognition, retry, and timeout messages, plus the checkout revision and
installed SpeechRecognition version. These timing logs omit recognized text and
request error details, but other TERI logs may contain private speech; review
all logs for sensitive information before sharing. A very short capture followed
by an unrecognized result can indicate noise or speaker playback triggering VAD,
but it does not establish the cause without Pi logs.
A question mark in the spoken answer triggers follow-up listening, so rhetorical
questions can occasionally open a window. Face-enrollment and place-naming
prompts in a wake interaction also use the ten-second speech-start wait. No
live Pi validation is implied by the hardware-free tests.

### Conversation expressions

Groq is asked for spoken text and separate expression metadata. Valid expressions
are neutral, curious, happy, and smirk; malformed or missing metadata falls back
to neutral, and structured or malformed output is never read aloud as a label.
During actual playback the chosen expression is shown, while the mouth continues
to follow speech audio. It returns toward neutral after playback. Built-in
commands keep their existing priority and use the neutral expression. A rare
one-shot eye-roll gesture is separate from expressions and has a 60-second
cooldown. Playback is serialized, so queued utterances cannot reset one
another’s expressions.

The prompt asks TERI to be warm, playful when appropriate, and kind and direct
on difficult topics. A conservative local keyword check and a playful-tone
requirement suppress smirks and eye rolls for recognized sensitive contexts.
This is not a complete understanding of emotional context, and an AI response
can still get tone wrong; test it with actual conversations before relying on
its judgment. Invalid or unknown gesture labels are ignored. The existing gaze
interface is unchanged; an eye roll temporarily overrides gaze and then returns
to its stored targets.

On the Pi, start TERI as described above and ask a few non-built-in questions,
including a lighthearted question and a serious one. Watch the face during the
answer and afterward, and listen for natural mouth pauses. Confirm no JSON or
expression names are spoken, then ask for the time to check built-in commands.
Eye rolls are intentionally infrequent, so they may not appear during a short
test. Run `python -m unittest discover -s tests` for hardware-free coverage.

### Shutdown and historical backup

On exit, both active entry points stop accepting wake words and wait for an active voice interaction and the audio worker to finish before closing Pygame. The alternate `main.py` also waits for its asynchronous speech prompts. Microphone capture normally has listening limits, but speech synthesis, recognition, command handling, device reads, and other external calls cannot always be interrupted safely. If one does not return, graceful shutdown can wait indefinitely and logs a waiting message every five seconds; forcibly terminating the process cannot guarantee application-level cleanup. The sleep-mode alarm has its own background thread and is outside the wake-worker shutdown coordination.

`TERI/teri_brain_backup.py` is a historical backup, not the active launch-script entry point. It still expects the removed Porcupine interface in `audio_module.py` and cannot run unchanged with the current local-wake audio module. The launch script uses `teri_brain.py`.

### Speech-driven mouth animation

TERI’s layered mouth retains the existing speech animation: decoded gTTS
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

### Layered face preview and gaze

The face uses pre-rendered cyan and dark artwork for the faceplate, irises,
eyelids, brows, and mouth. Each pupil, brow, lid and the mouth can move
independently. Pygame loads the PNGs once and caches scaled, brightness-adjusted
layers until the display size or sleep brightness changes. Eleven cached lid
and mask frames animate blinks; only a small eye surface is composited each
frame. No live blur is needed. The
original `open.png` and `closed.png` remain in the repository but are not used
by the active face displays.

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

Other callers can use the shared controller without touching Pygame:

```python
from robot_face import face_animator
face_animator.set_gaze(0.5, -0.2, eye="both")  # left, right, or both
face_animator.set_gaze(-0.4, 0.1, eye="left")
face_animator.clear_gaze()  # resume idle for both eyes
face_animator.set_expression("curious")  # neutral, curious, happy, smirking, eye-roll
face_animator.set_expression("smirking")
face_animator.set_brow(0.7, eye="right")  # -1 lowered to 1 raised
face_animator.clear_brow(eye="right")      # return to expression pose
```

Coordinates are normalized, with negative x to the left and negative y up;
out-of-range vectors are clamped. The calls are thread-safe and gaze eases to
the target. `clear_gaze(eye="left")` releases just one eye. Groq conversation responses select expressions
from a validated list; other callers can set them manually. The one-shot `eye-roll` temporarily controls
both pupils, then returns them to their stored targets; switch to another
expression and back to replay it. Speech still controls the open mouth in every
expression, while brows remain expressive. The glow is baked into the artwork,
so there is no live blur.

`TERI/face_preview.png` shows the smirking pose. It is rendered by
`python TERI/render_face_still.py` using the same layer compositor with a Pillow
adapter; Pygame/SDL compositing and scaling may look slightly different. The
optional `python TERI/create_face_art.py` rebuilds the artwork with Pillow;
neither script is needed on the robot. These are stylized layers rather than
the reference’s fully rendered 3D surfaces, and blinks use 11 discrete poses.
The actual Pi frame rate, memory use, and appearance need verification on the
target display.


### Face tracking on the Pi

Face tracking runs automatically in the normal robot launch, including while
the camera display is selected. It reads the existing shared camera frames and
uses OpenCV's bundled Haar frontal-face cascade at a reduced resolution and
about five checks per second. The largest detected face controls the gaze; no
recognition, enrollment, image saving, or Coral is involved in tracking.
OpenCV must include its `haarcascade_frontalface_default.xml` data file (as
the standard Python OpenCV packages do). If it cannot load, a log message is
emitted and idle gaze continues. The standalone face preview does not start
the camera or tracker.

Set these environment variables before starting TERI (for example, prefix the
normal launch command with `TERI_CAMERA_ROTATION=180`):

- `TERI_FACE_TRACKING=0` disables tracking; default `1`.
- `TERI_CAMERA_ROTATION=0`, `90`, `180`, or `270` rotates the captured image
  clockwise to make faces upright for detection; default `0`.
- `TERI_CAMERA_MIRROR=1` reverses horizontal gaze after rotation; default `1`.
  Set it to `0` if the pupils follow in the wrong horizontal direction.
- `TERI_CAMERA_FLIP_VERTICAL=1` reverses vertical gaze after rotation; default
  `0`. These settings affect tracking only, not the camera-mode picture.

To check on the Pi, start TERI normally and confirm camera mode still shows a
clear live picture. Switch to face mode, stand in front of the camera in good
light, and move slowly left, right, up, and down. Adjust rotation first if
upright faces are not detected, then mirror and vertical flip if gaze moves
the wrong way. Look away or leave the frame: after roughly one second the
pupils should ease back to idle. Check blinking, speech expressions, thinking
and an eye roll as well; thinking and eye rolls temporarily take precedence,
then tracking resumes. Try voice commands and conversation and return to
camera mode to verify they still work. Run the hardware-independent checks
with `python -m unittest discover -s tests`.
