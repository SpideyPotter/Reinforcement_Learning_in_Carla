"""Create a separate Town02 drive-to-parking benchmark; never overwrite road data."""
import copy
import math
from pathlib import Path
import numpy as np
import carla
from .benchmark import location, transform, to_transform
from .core import read_manifest, digest, dump


def freeze_parking(client, source, output):
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    if Path(output).exists():
        raise FileExistsError('Parking benchmark already frozen')
    manifest = copy.deepcopy(read_manifest(source))
    world = client.get_world()
    road_map = world.get_map()
    if digest(road_map.to_opendrive()) != manifest['map_sha256']:
        raise ValueError('Load the original Town02 map first')
    planner = GlobalRoutePlanner(road_map, 2.)
    entry = road_map.get_waypoint(carla.Location(x=189.69, y=209))
    goal = dict(name='Town02 east-side parking bay', center=[175., 205., 0.], yaw=-90.,
                width_m=3.5, length_m=7., hold_seconds=2.)
    all_signals = {tuple((s['light_id'], s['road_id'], s['lane_id'])): s
                   for r in manifest['routes'] for s in r['stop_lines']}
    # Collect every signal from the map, including roads absent from the old routes.
    for landmark in road_map.get_all_landmarks_of_type('1000001'):
        try:
            light = world.get_traffic_light_from_opendrive_id(landmark.id)
            if light is None:
                continue
            for wp in light.get_stop_waypoints():
                line = dict(light_id=light.get_opendrive_id(), center=location(wp.transform.location),
                            forward=location(wp.transform.get_forward_vector()), half_width=wp.lane_width/2,
                            road_id=wp.road_id, lane_id=wp.lane_id)
                all_signals[(line['light_id'],line['road_id'],line['lane_id'])]=line
        except RuntimeError:
            pass
    for route in manifest['routes']:
        path=[]
        for wp, command in planner.trace_route(to_transform(route['start']).location, entry.transform.location):
            position=location(wp.transform.location)
            if path and np.linalg.norm(np.array(position)-path[-1]['position']) < .05:
                continue
            path.append(dict(position=position,yaw=wp.transform.rotation.yaw,command=command.name,
                             lane_width=wp.lane_width,junction=wp.is_junction,road_id=wp.road_id,lane_id=wp.lane_id))
        tail=[]
        for angle in np.linspace(0,math.pi/2,9):
            tail.append((184.69+5*math.cos(angle),209+5*math.sin(angle),math.degrees(angle)+90))
        tail.extend([(182.,214.,180.),(180.,214.,180.)])
        for angle in np.linspace(math.pi/2,math.pi,9)[1:]:
            tail.append((180+5*math.cos(angle),209+5*math.sin(angle),math.degrees(angle)+90))
        tail.extend([(175.,207.,270.),(175.,205.,270.)])
        for x,y,yaw in tail:
            if np.linalg.norm(np.array([x,y])-np.array(path[-1]['position'][:2])) < .05:
                continue
            path.append(dict(position=[x,y,0.],yaw=yaw,command='LANEFOLLOW',lane_width=5.,junction=False,road_id=-1,lane_id=0))
        route.update(route=path, goal=dict(x=175.,y=205.,z=.5,pitch=0.,yaw=-90.,roll=0.),goal_spawn=None,
                     parking_goal=goal,length_m=float(np.linalg.norm(np.diff([p['position'] for p in path],axis=0),axis=1).sum()),
                     stop_lines=[s for s in all_signals.values() if any(p['road_id']==s['road_id'] and p['lane_id']==s['lane_id']
                                 and np.linalg.norm(np.array(p['position'])-s['center'])<6 for p in path)])
    manifest.update(task='drive_to_parking', parent_road_manifest_sha256=manifest['sha256'],
                    split_description='Separate starting routes in the same town; one shared parking destination.')
    manifest.update({k:v for k,v in manifest['routes'][0].items() if k not in ('id','split')})
    manifest.pop('sha256')
    manifest['sha256']=digest(manifest)
    dump(output,manifest)
    return manifest


if __name__ == '__main__':
    client=carla.Client('127.0.0.1',2000)
    client.set_timeout(10)
    result=freeze_parking(client,'learning/artifacts/state/benchmark.json','learning/artifacts/parking/benchmark.json')
    print('Frozen parking benchmark:',len(result['routes']),'routes; 30 development drives; destination',result['parking_goal'])
