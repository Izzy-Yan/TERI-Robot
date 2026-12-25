# motor_control.py
import sys
import time
import lgpio
from time import sleep

GPIOchip = 0  # Use the default GPIO chip

# Group A Motor pins (Left side)
ENA_A = 12
LN1_A = 17
LN2_A = 5
LN3_A = 27
LN4_A = 6
ENB_A = 13

# Group B Motor pins (Right side)
ENA_B = 18
LN1_B = 23
LN2_B = 24
LN3_B = 20
LN4_B = 21
ENB_B = 19

motor_pins = [
    ENA_A, LN1_A, LN2_A, LN3_A, LN4_A, ENB_A,
    ENA_B, LN1_B, LN2_B, LN3_B, LN4_B, ENB_B
]

handle = None

# =========================
# INIT / CLEANUP
# =========================

def init_motor_control():
    global handle
    try:
        handle = lgpio.gpiochip_open(GPIOchip)
        print("GPIO chip opened successfully.")
    except Exception as e:
        print(f"Error opening GPIO chip: {e}")
        sys.exit(1)

    for pin in motor_pins:
        lgpio.gpio_claim_output(handle, pin)
        sleep(0.05)

    return handle

def stop_motors():
    lgpio.gpio_write(handle, ENA_A, 0)
    lgpio.gpio_write(handle, ENA_B, 0)

def cleanup():
    global handle
    if handle:
        lgpio.gpiochip_close(handle)
        print("GPIO released.")

# =========================
# DIRECTION CONTROL
# (FINAL, CORRECT)
# =========================

def set_direction_forward():
    """Robot moves FORWARD"""

    # Left side forward
    lgpio.gpio_write(handle, LN1_A, 0)
    lgpio.gpio_write(handle, LN2_A, 1)
    lgpio.gpio_write(handle, LN3_A, 0)
    lgpio.gpio_write(handle, LN4_A, 1)

    # Right side forward (inverted wiring)
    lgpio.gpio_write(handle, LN1_B, 1)
    lgpio.gpio_write(handle, LN2_B, 0)
    lgpio.gpio_write(handle, LN3_B, 1)
    lgpio.gpio_write(handle, LN4_B, 0)

def set_direction_backward():
    """Robot moves BACKWARD"""

    # Left side backward
    lgpio.gpio_write(handle, LN1_A, 1)
    lgpio.gpio_write(handle, LN2_A, 0)
    lgpio.gpio_write(handle, LN3_A, 1)
    lgpio.gpio_write(handle, LN4_A, 0)

    # Right side backward (inverted wiring)
    lgpio.gpio_write(handle, LN1_B, 0)
    lgpio.gpio_write(handle, LN2_B, 1)
    lgpio.gpio_write(handle, LN3_B, 0)
    lgpio.gpio_write(handle, LN4_B, 1)

# =========================
# LINEAR MOVEMENT
# =========================

def move_forward(duration):
    print(f"[Motor] Moving forward for {duration}s")
    set_direction_forward()
    lgpio.gpio_write(handle, ENA_A, 1)
    lgpio.gpio_write(handle, ENA_B, 1)
    sleep(duration)
    stop_motors()

def move_backward(duration):
    print(f"[Motor] Moving backward for {duration}s")
    set_direction_backward()
    lgpio.gpio_write(handle, ENA_A, 1)
    lgpio.gpio_write(handle, ENA_B, 1)
    sleep(duration)
    stop_motors()

# =========================
# TURNING (FINAL FIX)
# =========================

def turn_left():
    print("[Motor] Turning left")

    lgpio.gpio_write(handle, ENA_A, 1)
    lgpio.gpio_write(handle, ENA_B, 1)

    # Left side backward
    lgpio.gpio_write(handle, LN1_A, 1)
    lgpio.gpio_write(handle, LN2_A, 0)
    lgpio.gpio_write(handle, LN3_A, 1)
    lgpio.gpio_write(handle, LN4_A, 0)

    # Right side forward
    lgpio.gpio_write(handle, LN1_B, 1)
    lgpio.gpio_write(handle, LN2_B, 0)
    lgpio.gpio_write(handle, LN3_B, 1)
    lgpio.gpio_write(handle, LN4_B, 0)

    sleep(0.4)
    stop_motors()

def turn_right():
    print("[Motor] Turning right")

    lgpio.gpio_write(handle, ENA_A, 1)
    lgpio.gpio_write(handle, ENA_B, 1)

    # Left side forward
    lgpio.gpio_write(handle, LN1_A, 0)
    lgpio.gpio_write(handle, LN2_A, 1)
    lgpio.gpio_write(handle, LN3_A, 0)
    lgpio.gpio_write(handle, LN4_A, 1)

    # Right side backward
    lgpio.gpio_write(handle, LN1_B, 0)
    lgpio.gpio_write(handle, LN2_B, 1)
    lgpio.gpio_write(handle, LN3_B, 0)
    lgpio.gpio_write(handle, LN4_B, 1)

    sleep(0.4)
    stop_motors()
