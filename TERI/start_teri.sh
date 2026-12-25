#!/bin/bash
# Start TERI with two-process architecture

echo "=== Starting TERI Robot System ==="

# Kill any existing processes
pkill -f vision_coral.py
pkill -f teri_brain.py
sleep 1

# Start vision process (Python 3.9) in background
echo "Starting vision process (Python 3.9)..."
source ~/teri_vision_env/bin/activate
python3.9 vision_coral.py > /tmp/teri_vision.log 2>&1 &
VISION_PID=$!
echo "Vision PID: $VISION_PID"
deactivate

# Wait for vision to initialize
sleep 3

# Start brain process (latest Python)
echo "Starting brain process..."
source ~/teri_env/bin/activate
python3 teri_brain.py

# When brain exits, kill vision too
echo "Brain exited, stopping vision..."
kill $VISION_PID 2>/dev/null

echo "=== TERI Shutdown Complete ==="
