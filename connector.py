import os
import sys
sys.path.append(r'/home/newcastleracing/carla/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg')

import carla
import random
import math
import pygame
import numpy as np
import time
import csv
import json
import cv2
import queue
import open3d as o3d
from maploader import MapLoader, find_weather
from imagebb import build_projection_matrix, get_image_point

# Connect to Carla client
client = carla.Client('localhost', 2000)
client.set_timeout(60)

seed = 42
world_name = 'FlatAsphaltFS'

print(client.get_available_maps())
world = client.load_world(world_name)

random.seed(seed)
settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 1.0/20
world.apply_settings(settings)

print('Connected to CARLA!')

# Set Weather
weather = 'poor'
world.set_weather(find_weather(weather))

# World Library
blueprint_library = world.get_blueprint_library()

# Set Track
track_name = 'circuit'
map_loader = MapLoader(track_name)
map_loader.load()
map_loader.preprocess()
middle, left, right = map_loader.offset()

# Plot Blue Cones
blue_cone = blueprint_library.find('static.prop.constructionconeblue')
for l in left[1:-1]:
    angle = random.randint(0,359)
    spawn_point = carla.Transform(
        carla.Location(x=l[0], y=l[1], z=0.0),
        carla.Rotation(pitch=0.0, yaw=angle, roll=0.0)
    )
    cone = world.spawn_actor(blue_cone, spawn_point)

# Plot Yellow Cones
yellow_cone = blueprint_library.find('static.prop.constructionconeyellow')
for r in right[1:-1]:
    angle = random.randint(0,359)
    spawn_point = carla.Transform(
        carla.Location(x=r[0], y=r[1], z=0.0),
        carla.Rotation(pitch=0.0, yaw=angle, roll=0.0)
    )
    cone = world.spawn_actor(yellow_cone, spawn_point)

# Plot Orange Cones
orange_cone = blueprint_library.find('static.prop.constructioncone')
orange_cone_loc = [right[0],right[-1], left[0], left[-1]]
for o in orange_cone_loc:
    angle = random.randint(0,359)
    spawn_point = carla.Transform(
        carla.Location(x=o[0], y=o[1], z=0.0),
        carla.Rotation(pitch=0.0, yaw=angle, roll=0.0)
    )
    cone = world.spawn_actor(orange_cone, spawn_point)

# Spawn a vehicle
bp = random.choice(blueprint_library.filter('vehicle.tesla.model3'))
dx = middle[-2][0] - middle[-1][0]
dy = middle[-2][1] - middle[-1][1]
yaw = math.degrees(math.atan2(dy, dx))
spawn_point = carla.Transform(
    carla.Location(x=middle[-1][0], y=middle[-1][1], z=1.0),
    carla.Rotation(pitch=0.0, yaw=yaw, roll=0.0)
)
vehicle = world.spawn_actor(bp, spawn_point)

# Set spectator to follow
spectator = world.get_spectator()
transform = carla.Transform(spawn_point.location + carla.Location(z=30), carla.Rotation(pitch=-90))
spectator.set_transform(transform)

# DONT CHANGE, WILL HAVE BAD TIME IF LOADING SENSORS TO NON EXISTANT CAR
time.sleep(10)

# Bounding Box Globals
edges = [[0,1], [1,3], [3,2], [2,0], [0,4], [4,5], [5,1], [5,7], [7,6], [6,4], [6,2], [7,3]]
K = build_projection_matrix(1920, 1080, 90.0)

print('Creating Sensors')
# Create new data test dir for each run
test_number = len(os.listdir('data/'))
root_dir = f'data/run{test_number:03d}_{track_name}_{weather}'
os.makedirs(root_dir)

camera_dir = f'{root_dir}/camera'
os.makedirs(camera_dir)

lidar_dir = f'{root_dir}/lidar'
os.makedirs(lidar_dir)

ground_truth_dir = f'{root_dir}/ground_truth'
os.makedirs(ground_truth_dir)

# Camera
camera_x = 1.5
camera_z = 2.5
camera_bp = blueprint_library.find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '1280')
camera_bp.set_attribute('image_size_y', '720')
camera_bp.set_attribute('sensor_tick', '0.1')
camera_bp.set_attribute('fov', '90')
camera_transform = carla.Transform(carla.Location(x=camera_x, z=camera_z))
camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)
camera_queue = queue.Queue()
camera.listen(camera_queue.put)

# Lidar
lidar_x = 1.5
lidar_z = 2.5
lidar_bp = blueprint_library.find('sensor.lidar.ray_cast')
lidar_bp.set_attribute('range', '100')
lidar_bp.set_attribute('channels', '64')
lidar_bp.set_attribute('horizontal_fov', '360')
lidar_bp.set_attribute('rotation_frequency', '20')
lidar_bp.set_attribute('points_per_second', '1300000')
lidar_bp.set_attribute('sensor_tick', '0.0')
lidar_transform = carla.Transform(carla.Location(x=lidar_x, z=lidar_z))
lidar = world.spawn_actor(lidar_bp, lidar_transform, attach_to=vehicle)
def process_lidar(point_cloud, data_dir):
    filename = f'{data_dir}/{point_cloud.frame}_lidar.ply'
    point_cloud.save_to_disk(filename)
lidar.listen(lambda point_cloud: process_lidar(point_cloud, lidar_dir))

# Init pygame for keyboard control
pygame.init()
display = pygame.display.set_mode((1280, 720))
pygame.display.set_caption('Keyboard Controller')

clock = pygame.time.Clock()
control = carla.VehicleControl()
frame = 0
try:
    # Save Metadata
    weather = world.get_weather()
    metadata = {
        'track_name': track_name,
        'world': {
            'world_name': world_name,
            'fixed_delta_seconds': settings.fixed_delta_seconds,
            'synchronous_mode': settings.synchronous_mode
        },
        'seed_number': seed,
        'weather': {
            'cloudiness': weather.cloudiness,
            'precipitation': weather.precipitation,
            'precipitation_deposits': weather.precipitation_deposits,
            'wind_intensity': weather.wind_intensity,
            'sun_azimuth_angle': weather.sun_azimuth_angle,
            'sun_altitude_angle': weather.sun_altitude_angle,
            'fog_density': weather.fog_density,
            'fog_distance': weather.fog_distance,
            'wetness': weather.wetness
        },
        'camera_position': {
            'camera_x': camera_x,
            'camera_z': camera_z
        },
        'lidar_position': {
            'lidar_x': lidar_x,
            'lidar_z': lidar_z
        }
    }
    # Serializing json
    meta = json.dumps(metadata, indent=4)

    # Writing to sample.json
    with open(f'{root_dir}/metadata.json', 'w') as json_file:
        json_file.write(meta)

    # Loop Simulator
    print('Running Sim')
    while True:
        frame = world.tick()
        try:
            image = camera_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        actors = world.get_actors().filter('*static*')
        inverse_matrix = np.array(camera.get_transform().get_inverse_matrix())
        img = np.reshape(np.copy(image.raw_data), (image.height, image.width, 4))
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = np.reshape(array, (image.height, image.width, 4))
        rgb_image = array[:, :, :3]
        filename = f'{camera_dir}/{image.frame}_camera.png'
        surface = pygame.surfarray.make_surface(rgb_image.swapaxes(0, 1))
        display.blit(surface, (0, 0))
        pygame.display.flip()
        cv2.imwrite(filename, rgb_image)
        
        def get_relative_xyz(inverse_matrix, actor):
            actor_loc = actor.get_location()
            actor_vector = np.array([actor_loc.x, actor_loc.y, actor_loc.z, 1.0])
            relative = inverse_matrix @ actor_vector
            return relative[:3]

        # Get the camera matrix
        # world_2_camera = np.array(camera.get_transform().get_inverse_matrix())

        # for npc in actors:
        #     bb = npc.bounding_box
        #     dist = npc.get_transform().location.distance(camera.get_transform().location)

        #     # Calculate the dot product between the forward vector
        #     forward_vec = vehicle.get_transform().get_forward_vector()
        #     ray = npc.get_transform().location - vehicle.get_transform().location
        #     if forward_vec.dot(ray) > 0:
        #         p1 = get_image_point(bb.location, K, world_2_camera)
        #         verts = [v for v in bb.get_world_vertices(npc.get_transform())]
        #         for edge in edges:
        #             p1 = get_image_point(verts[edge[0]], K, world_2_camera)
        #             p2 = get_image_point(verts[edge[1]],  K, world_2_camera)
        #             if p1 is None or p2 is None:
        #                 continue
        #             if not (0 <= p1[0] < 1920 and 0 <= p1[1] < 1080 and 0 <= p2[0] < 1920 and 0 <= p2[1] < 1080):
        #                 continue
        #             cv2.line(img, (int(p1[0]),int(p1[1])), (int(p2[0]),int(p2[1])), (255,0,0, 255), 1)        
        # cv2.imwrite(f'{camera_dir}/{image.frame}_truth.png', img)

        # Save ground truths to csv along with track name
        # Open CSV file to write
        with open(f'{ground_truth_dir}/{frame}_actors.csv', 'w', newline='') as csvfile:
            fieldnames = [
                'id',
                'type_id',
                'location_x',
                'location_y',
                'location_z',
                'rotation_pitch',
                'rotation_yaw',
                'rotation_roll',
                'velocity_x',
                'velocity_y',
                'velocity_z',
                'width',
                'length',
                'height',
                'relative_location_x',
                'relative_location_y',
                'relative_location_z'
            ]
            
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for actor in actors:
                loc = actor.get_location()
                rel_loc = get_relative_xyz(inverse_matrix, actor)
                rot = actor.get_transform().rotation
                vel = actor.get_velocity()
                bbox = actor.bounding_box
                extent = bbox.extent
            
                writer.writerow({
                    'id': actor.id,
                    'type_id': actor.type_id,
                    'location_x': loc.x,
                    'location_y': loc.y,
                    'location_z': loc.z,
                    'rotation_pitch': rot.pitch,
                    'rotation_yaw': rot.yaw,
                    'rotation_roll': rot.roll,
                    'velocity_x': vel.x,
                    'velocity_y': vel.y,
                    'velocity_z': vel.z,
                    'width': extent.x,
                    'length': extent.y,
                    'height': extent.z,
                    'relative_location_x': rel_loc[0],
                    'relative_location_y': rel_loc[1],
                    'relative_location_z': rel_loc[2]
                })
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise KeyboardInterrupt

            keys = pygame.key.get_pressed()

            control.throttle = 0.5 if keys[pygame.K_w] else 0.0
            control.brake = 1.0 if keys[pygame.K_s] else 0.0
            control.steer = -1.0 if keys[pygame.K_a] else 1.0 if keys[pygame.K_d] else 0.0
            control.hand_brake = keys[pygame.K_SPACE]

            vehicle.apply_control(control)
        clock.tick(30)

except KeyboardInterrupt:
    print('Quitting Sim...')
    vehicle.destroy()
    pygame.quit()