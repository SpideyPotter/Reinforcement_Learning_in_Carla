import carla

client = carla.Client("127.0.0.1", 2000)
client.set_timeout(30.0)

world = client.load_world("Town02")
print("Loaded map:", world.get_map().name)
