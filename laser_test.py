from gpiozero import Button
import time

# Sensor powered at 3.3V, signal on GPIO26, with a 1k pull-up to 3.3V.
# pull_up=True uses the Pi's internal pull-up too (harmless alongside your 1k,
# and helps keep the line steady).
beam = Button(26, pull_up=True)

print("Break-beam test. Ctrl+C to stop.")
print("Step 1: leave the beam ALONE for a few seconds - watch for flicker.")
print("Step 2: pass your hand through the gap a few times.\n")

last_state = None
flips_while_idle = 0
start = time.time()
idle_phase = True

try:
    while True:
        pressed = beam.is_pressed   # True = pin pulled LOW
        state = "LOW (pin grounded)" if pressed else "HIGH (pin at 3.3V)"

        if state != last_state:
            print(f"[{time.strftime('%H:%M:%S')}] {state}")
            last_state = state
            if idle_phase:
                flips_while_idle += 1

        # After 5 seconds, report whether it was stable while idle
        if idle_phase and time.time() - start > 5:
            idle_phase = False
            if flips_while_idle <= 2:
                print("\n--> Idle reading looks STABLE. Good. Now wave your hand through.\n")
            else:
                print("\n--> Idle reading is FLICKERING. Note this - may need 5V + divider.\n")

        time.sleep(0.01)

except KeyboardInterrupt:
    print("\nStopped.")
