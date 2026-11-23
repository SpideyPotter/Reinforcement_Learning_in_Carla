"""Display live SDL axes without connecting to CARLA or a COM port."""
import argparse
import time
import hid
import pygame
from controller import discover


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='PRJ_IV')
    parser.add_argument('--joystick-index', type=int)
    parser.add_argument('--seconds', type=float, default=0, help='0 runs until Esc/Ctrl+C')
    args = parser.parse_args()
    pygame.init()
    try:
        print('HID joystick interfaces (no serial ports opened):', flush=True)
        for device in hid.enumerate():
            if device.get('usage_page') == 1 and device.get('usage') in (4, 5):
                print(f"  {device['vendor_id']:04X}:{device['product_id']:04X} {device['product_string']}", flush=True)
        joystick = discover(args.name, args.joystick_index)
        screen = pygame.display.set_mode((780, 260))
        pygame.display.set_caption('Controller probe - move wheel, then each pedal separately')
        font = pygame.font.Font(None, 28)
        start = time.monotonic()
        last_print = 0
        while not args.seconds or time.monotonic() - start < args.seconds:
            for event in pygame.event.get():
                if event.type == pygame.JOYDEVICEREMOVED and event.instance_id == joystick.get_instance_id():
                    raise RuntimeError('Joystick disconnected')
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return
            values = [joystick.get_axis(i) for i in range(joystick.get_numaxes())]
            line = '   '.join(f'axis {i}: {v:+.4f}' for i, v in enumerate(values))
            screen.fill((22, 26, 32))
            for i, text in enumerate([joystick.get_name(), line, 'Move wheel left/right; release/press accelerator; release/press brake.', 'Esc closes. Report the axis number and endpoints for each control.']):
                screen.blit(font.render(text, True, 'white'), (15, 25 + i * 48))
            pygame.display.flip()
            if time.monotonic() - last_print >= 0.25:
                print(line, flush=True)
                last_print = time.monotonic()
            time.sleep(0.02)
    finally:
        pygame.quit()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
