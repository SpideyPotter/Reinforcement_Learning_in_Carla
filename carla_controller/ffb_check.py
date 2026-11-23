"""Bounded centering/damping check; firmware enforces the +/-450 degree limit."""
import argparse
import time
from ffb import Feedback
from tuning import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', help='Controller USB serial port; otherwise auto-detected')
    args = parser.parse_args()
    feedback = Feedback(0x1eaf, 0x0032, args.port, settings=load_settings())
    try:
        feedback.arm()
        print('Feedback enabled for 12 seconds; firmware +/-450 degree cutoff active.', flush=True)
        deadline = time.monotonic() + 12
        last_print = 0
        while time.monotonic() < deadline:
            started = time.monotonic()
            feedback.update(0)
            if time.monotonic() - last_print >= 0.25:
                print(f'angle={feedback.angle:.2f} velocity={feedback.velocity:.2f} pwm={feedback.pwm:.2f}% fault={feedback.fault}', flush=True)
                last_print = time.monotonic()
            time.sleep(max(0, 0.02 - (time.monotonic() - started)))
    finally:
        feedback.close()
        print('Feedback OFF sent; serial closed.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        raise SystemExit(str(exc))
