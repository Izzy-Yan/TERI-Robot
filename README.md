# TERI-Robot
TERI (Technological Exploration of Robotic Intelligence) is a low-cost AI-powered personal assistant robot built on a Raspberry Pi. TERI can recognize faces, respond to voice commands, learn new information, and interact with users through a dynamic visual display and natural conversation.

## openWakeWord voice setup on Raspberry Pi

The launch script runs `TERI/teri_brain.py`. Wake detection is local; the existing Google speech recognition, gTTS speech output, and Together AI fallback still require network access. The default wake model is `TERI/models/hey_teri.onnx`; it is not included in this repository. Set `TERI_WAKEWORD_MODEL` to an absolute path to use another openWakeWord ONNX model, and optionally set `TERI_WAKEWORD_THRESHOLD` to a value greater than 0 and at most 1 (default `0.5`). A `.ppn` Porcupine model cannot be used.

These steps assume 64-bit Raspberry Pi OS, Python 3.11, working default microphone and speaker devices, and the existing TERI brain environment (`~/teri_env`) with its other application and hardware dependencies already installed. They install the **additional audio dependencies**, not the entire robot application. Package availability varies by OS and Python version; check `uname -m` and `python --version` if installation fails. `audioop`, used by the existing command listener, requires Python 3.12 or earlier unless a compatible replacement is installed.

```bash
sudo apt update
sudo apt install python3-venv python3-dev portaudio19-dev libasound2-dev alsa-utils
source ~/teri_env/bin/activate
python -m pip install --upgrade pip
python -m pip install 'numpy<2' 'openwakeword==0.6.0' onnxruntime PyAudio SpeechRecognition gTTS pygame
python -c 'import openwakeword; openwakeword.utils.download_models()'
```

The download supplies openWakeWord's shared feature models as well as its standard wake models; it requires internet and writes into the installed package's resources. On some Pi OS/Python combinations the upstream Linux package's `tflite-runtime` dependency has no compatible wheel, even though TERI uses ONNX. If pip reports this, use a compatible 64-bit Python environment instead of assuming the install succeeded. Consult the [openWakeWord installation instructions](https://github.com/dscripka/openWakeWord#installation). The existing launch script also expects `~/teri_vision_env`, the hardware libraries, and runs from the `TERI` directory.

### Create “Hey Teri”

Training happens on a Colab-hosted machine, not the Pi. You need a Google account, a browser, internet access, and sufficient Colab runtime/storage; no GPU is required on the Pi. The upstream notebook uses a GPU for synthetic speech generation; Colab GPU availability and quotas vary, and its older pinned dependencies may require adjustment as Colab changes.

1. Open the upstream [automatic training notebook in Colab](https://colab.research.google.com/github/dscripka/openWakeWord/blob/main/notebooks/automatic_model_training.ipynb), sign in, and save a copy to your Drive. Select a GPU via **Runtime → Change runtime type**, if available.
2. Run the environment setup and download-data cells in order. In the configuration cell, change `config["target_phrase"]` to `["hey teri"]`; keep the `model_name` line, which will produce `hey_teri`. Run that cell to save `my_model.yaml`.
3. Run the three training cells in order: generate clips, augment clips, then train the model. The notebook generates synthetic examples and uses downloaded noise and negative data. It saves `my_custom_model/hey_teri.onnx` in the Colab runtime. The optional TFLite conversion cell is not needed by TERI.
4. In Colab's Files panel, download `my_custom_model/hey_teri.onnx` before the runtime is deleted. Transfer it to the Pi as `~/TERI-Robot/TERI/models/hey_teri.onnx` (create that directory first), or use `TERI_WAKEWORD_MODEL` to point to its actual location. A renamed existing model does not learn a new phrase.
5. Evaluate with real voices, room noise, and negative phrases recorded separately from training data. Retrain or tune the threshold if needed. See [upstream training documentation](https://github.com/dscripka/openWakeWord#training-new-models) for a more configurable workflow.

### Test on the Pi

1. Verify the Pi's default microphone and speaker independently, for example with `arecord -d 3 -f S16_LE -r 16000 -c 1 /tmp/teri-test.wav` followed by `aplay /tmp/teri-test.wav`. Check `arecord -l` and ALSA default device settings if needed.
2. Before a custom model is ready, locate the downloaded ONNX model for **Hey Jarvis** and use that phrase for a temporary end-to-end test:

   ```bash
   source ~/teri_env/bin/activate
   python -c 'import openwakeword, pathlib; print("\n".join(str(p) for p in pathlib.Path(openwakeword.__file__).parent.rglob("*jarvis*.onnx")))'
   export TERI_WAKEWORD_MODEL=/absolute/path/to/the/printed/hey_jarvis_model.onnx
   cd /path/to/TERI-Robot/TERI
   python teri_brain.py
   ```

   Use the actual printed path, not the example placeholder. This tests “Hey Jarvis,” not “Hey Teri.” Alternatively, set the environment variable and run `./start_teri.sh` from the same directory to exercise the normal two-process launch.
3. Say the selected wake phrase, wait for “Yes?”, then give a command such as “what time is it.” Check the logs for `Wake word detected!`, recognized text, and errors. Repeat to check that listening resumes after a command; also test silence, ordinary conversation, speech from the speaker, different distances, and room noise for missed and false activations.
4. Switch `TERI_WAKEWORD_MODEL` to the trained “Hey Teri” ONNX file and repeat the tests with “Hey Teri.” Adjust `TERI_WAKEWORD_THRESHOLD` and restart: lower values can improve sensitivity but increase false triggers; higher values can have the opposite effect. Record results before deciding on a threshold.

The microphone must support 16 kHz mono 16-bit capture. The wake stream is closed during command capture and reopened afterward; command capture continues to use the existing default microphone and silence/timeout behavior. No wake-word performance on a Pi is claimed without testing there.

### Shutdown and historical backup

On exit, both active entry points stop accepting wake words and wait for an active voice interaction and the audio worker to finish before closing Pygame. The alternate `main.py` also waits for its asynchronous speech prompts. Microphone capture normally has listening limits, but speech synthesis, recognition, command handling, device reads, and other external calls cannot always be interrupted safely. If one does not return, graceful shutdown can wait indefinitely and logs a waiting message every five seconds; forcibly terminating the process cannot guarantee application-level cleanup. The sleep-mode alarm has its own background thread and is outside the wake-worker shutdown coordination.

`TERI/teri_brain_backup.py` is a historical backup, not the active launch-script entry point. It still expects the removed Porcupine interface in `audio_module.py` and cannot run unchanged with the current openWakeWord audio module. The launch script uses `teri_brain.py`.
