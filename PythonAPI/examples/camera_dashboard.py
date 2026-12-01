
import os
import time
import threading

import carla
import pygame
import numpy as np


# ---------------- CONFIGURATION ----------------

HOST = "127.0.0.1"
PORT = 2000

FRONT_SIZE = (1280, 720)
SIDE_SIZE = (480, 270)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "camera_dataset")

# Start with built-in autopilot OFF.
# Press P to toggle it during testing.

# ------------------------------------------------

pygame.init()
pygame.font.init()

WIDTH, HEIGHT = 1400, 610
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("CARLA Multi-Camera Dashboard")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 22)
small_font = pygame.font.SysFont("Arial", 16)

client = carla.Client(HOST, PORT)
client.set_timeout(10.0)
world = client.get_world()
blueprints = world.get_blueprint_library()

vehicle = None
sensors = []
latest_frames = {}
frame_lock = threading.Lock()

recording = False
autopilot = False
running = True

camera_specs = {
    "FRONT": {
        "size": FRONT_SIZE,
        "fov": 110,
        "transform": carla.Transform(
            carla.Location(x=1.5, y=0.0, z=1.65),
            carla.Rotation(pitch=0, yaw=0, roll=0)
        ),
    },
    "LEFT": {
        "size": SIDE_SIZE,
        "fov": 100,
        "transform": carla.Transform(
            carla.Location(x=1.0, y=-0.35, z=1.55),
            carla.Rotation(pitch=-3, yaw=-40, roll=0)
        ),
    },
    "RIGHT": {
        "size": SIDE_SIZE,
        "fov": 100,
        "transform": carla.Transform(
            carla.Location(x=1.0, y=0.35, z=1.55),
            carla.Rotation(pitch=-3, yaw=40, roll=0)
        ),
    },
}


def on_camera_image(image, name):
    """Receive camera frames without blocking the display loop."""
    global recording

    width = image.width
    height = image.height

    bgra = np.frombuffer(image.raw_data, dtype=np.uint8)
    bgra = bgra.reshape((height, width, 4))

    # CARLA returns BGRA; convert to RGB and copy the frame.
    rgb = bgra[:, :, :3][:, :, ::-1].copy()

    with frame_lock:
        latest_frames[name] = rgb

    # Save frames only when recording is enabled.
    if recording:
        folder = os.path.join(OUTPUT_DIR, name.lower())
        os.makedirs(folder, exist_ok=True)
        image.save_to_disk(
            os.path.join(folder, "%08d.png" % image.frame)
        )


def spawn_camera(name, spec):
    bp = blueprints.find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(spec["size"][0]))
    bp.set_attribute("image_size_y", str(spec["size"][1]))
    bp.set_attribute("fov", str(spec["fov"]))
    bp.set_attribute("sensor_tick", "0.1")

    camera = world.spawn_actor(
        bp,
        spec["transform"],
        attach_to=vehicle
    )

    camera.listen(
        lambda image, camera_name=name:
        on_camera_image(image, camera_name)
    )
    sensors.append(camera)


def draw_camera(name, rect):
    with frame_lock:
        frame = latest_frames.get(name)

    if frame is not None:
        # Pygame surfaces use width x height ordering.
        surface = pygame.surfarray.make_surface(
            np.swapaxes(frame, 0, 1)
        )
        surface = pygame.transform.smoothscale(
            surface, (rect.width, rect.height)
        )
        screen.blit(surface, rect.topleft)
    else:
        pygame.draw.rect(screen, (35, 35, 35), rect)
        label = small_font.render(
            "Waiting for " + name + " camera...",
            True, (255, 255, 255)
        )
        screen.blit(label, (rect.x + 10, rect.y + 10))

    pygame.draw.rect(screen, (220, 220, 220), rect, 2)


try:
    # Spawn an ego vehicle.
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("This map has no vehicle spawn points.")

    vehicle_bp = blueprints.find("vehicle.tesla.model3")
    vehicle = world.try_spawn_actor(vehicle_bp, spawn_points[0])

    if vehicle is None:
        # Fall back to another available vehicle/spawn point.
        candidates = blueprints.filter("vehicle.*")
        for spawn_point in spawn_points[1:]:
            vehicle_bp = candidates[0]
            vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
            if vehicle is not None:
                break

    if vehicle is None:
        raise RuntimeError(
            "Could not spawn a vehicle. Try another map or free spawn point."
        )

    vehicle.set_autopilot(False)

    # Attach all three cameras.
    for name, spec in camera_specs.items():
        spawn_camera(name, spec)

    print("Camera dashboard started.")
    print("W/S: throttle/brake | A/D: steer")
    print("P: toggle CARLA autopilot | R: record images")
    print("ESC: quit")

    front_rect = pygame.Rect(10, 70, 900, 506)
    left_rect = pygame.Rect(930, 70, 450, 253)
    right_rect = pygame.Rect(930, 337, 450, 239)

    while running:
        throttle = 0.0
        brake = 0.0
        steer = 0.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_p:
                    autopilot = not autopilot
                    vehicle.set_autopilot(autopilot)
                    print("Autopilot:", autopilot)

                elif event.key == pygame.K_r:
                    recording = not recording
                    print("Recording:", recording)
                    if recording:
                        os.makedirs(OUTPUT_DIR, exist_ok=True)

        keys = pygame.key.get_pressed()

        if not autopilot:
            if keys[pygame.K_w] or keys[pygame.K_UP]:
                throttle = 0.55

            if keys[pygame.K_s] or keys[pygame.K_DOWN]:
                brake = 0.7

            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                steer = -0.45

            if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                steer = 0.45

            vehicle.apply_control(
                carla.VehicleControl(
                    throttle=throttle,
                    brake=brake,
                    steer=steer,
                    hand_brake=keys[pygame.K_SPACE]
                )
            )

        screen.fill((18, 22, 28))

        title = font.render(
            "CARLA CAMERA DASHBOARD | " +
            ("AUTOPILOT ON" if autopilot else "MANUAL CONTROL"),
            True, (255, 255, 255)
        )
        screen.blit(title, (10, 10))

        draw_camera("FRONT", front_rect)
        draw_camera("LEFT", left_rect)
        draw_camera("RIGHT", right_rect)

        status = small_font.render(
            "WASD: Drive | P: Autopilot | R: Record: " +
            ("ON" if recording else "OFF") +
            " | ESC: Exit",
            True, (255, 255, 255)
        )
        screen.blit(status, (10, 585))

        pygame.display.flip()
        clock.tick(30)

finally:
    # Clean up sensors and vehicle when the dashboard closes.
    for sensor in sensors:
        try:
            sensor.stop()
            sensor.destroy()
        except Exception:
            pass

    if vehicle is not None:
        try:
            vehicle.set_autopilot(False)
            vehicle.destroy()
        except Exception:
            pass

    pygame.quit()
    print("Dashboard closed.")
