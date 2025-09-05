import os
import sys
import numpy as np
from svgpathtools import svg2paths
import matplotlib.pyplot as plt

sys.path.append(r'/home/newcastleracing/carla/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg')

import carla

class MapLoader:
    def __init__(self, name):
        self.name = name
        self.path = []
        self.coords = []

    def load(self):
        paths, attributes = svg2paths(f'maps/{self.name}.svg')
        self.path = paths[0]

    def preprocess(self, scale=1, interval=5):
        def sample_path_at_intervals(path, interval):
            length = path.length()
            num_samples = int(length // interval)
            points = [path.point(path.ilength(i * interval)) for i in range(num_samples + 1)]
            return [(p.real, p.imag) for p in points]

        coords = sample_path_at_intervals(self.path, interval=interval)
        self.coords = [(x * scale, y * scale) for x, y in coords]

    def offset(self, offset=5):
        def compute_normals(coords):
            normals = []
            for i in range(1, len(coords)):
                x1, y1 = coords[i - 1]
                x2, y2 = coords[i]
                dx, dy = x2 - x1, y2 - y1
                length = np.hypot(dx, dy)
                nx, ny = -dy / length, dx / length
                normals.append((nx, ny))
            normals.append(normals[-1])
            return normals

        def offset_coords(coords, normals, distance):
            return [(x + nx * distance, y + ny * distance) for (x, y), (nx, ny) in zip(coords, normals)]

        normals = compute_normals(self.coords)
        middle = offset_coords(self.coords, normals, 0)
        left = offset_coords(self.coords, normals, offset)
        right = offset_coords(self.coords, normals, -offset)
        return middle, left, right

def find_weather(weather):
    if weather=='clear':
        return carla.WeatherParameters(
            cloudiness=0.0,
            precipitation=0.0,
            precipitation_deposits=0.0,
            wind_intensity=0.0,
            sun_azimuth_angle=90.0,
            sun_altitude_angle=75.0,
            fog_density=0.0,
            fog_distance=1000.0,
            wetness=0.0
        )
    elif weather=='mild':
        return carla.WeatherParameters(
            cloudiness=60.0,
            precipitation=50.0,
            precipitation_deposits=40.0,
            wind_intensity=20.0,
            sun_azimuth_angle=90.0,
            sun_altitude_angle=50.0,
            fog_density=30.0,
            fog_distance=80.0,
            wetness=60.0
        )
    elif weather=='poor':
        return carla.WeatherParameters(
            cloudiness=90.0,
            precipitation=100.0,
            precipitation_deposits=80.0,
            wind_intensity=50.0,
            sun_azimuth_angle=90.0,
            sun_altitude_angle=20.0,
            fog_density=80.0,
            fog_distance=20.0,
            wetness=100.0
        )