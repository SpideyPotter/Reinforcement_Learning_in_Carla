"""Freeze longer no-lane-change routes ending with automatic parking."""
import copy
import numpy as np
import carla
from pathlib import Path
from .benchmark import location,to_transform
from .core import read_manifest,digest,dump


def freeze_activities(client,source,output):
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    if Path(output).exists():raise FileExistsError('Choose a new manifest; never overwrite collected routes')
    m=copy.deepcopy(read_manifest(source))
    world=client.get_world();road_map=world.get_map()
    if digest(road_map.to_opendrive())!=m['map_sha256']:raise ValueError('Town02 map differs')
    planner=GlobalRoutePlanner(road_map,2.)
    checkpoints=[road_map.get_waypoint(carla.Location(x=x,y=y)).transform.location
                 for x,y in [(80,105),(189.69,209)]]
    signals={}
    for landmark in road_map.get_all_landmarks_of_type('1000001'):
        light=world.get_traffic_light_from_opendrive_id(landmark.id)
        if light is None:continue
        for wp in light.get_stop_waypoints():
            line=dict(light_id=light.get_opendrive_id(),center=location(wp.transform.location),
                      forward=location(wp.transform.get_forward_vector()),half_width=wp.lane_width/2,
                      road_id=wp.road_id,lane_id=wp.lane_id)
            signals[(line['light_id'],line['road_id'],line['lane_id'])]=line
    for route in m['routes']:
        tail=[copy.deepcopy(p) for p in route['route'] if p['road_id']==-1]
        path=[]; previous=to_transform(route['start']).location
        for target in checkpoints:
            for wp,command in planner.trace_route(previous,target):
                if command.name.startswith('CHANGELANE'):raise ValueError('Lane change found in no-lane-change track')
                p=location(wp.transform.location)
                if path and np.linalg.norm(np.array(p)-path[-1]['position'])<.05:continue
                path.append(dict(position=p,yaw=wp.transform.rotation.yaw,command=command.name,lane_width=wp.lane_width,
                                 junction=wp.is_junction,road_id=wp.road_id,lane_id=wp.lane_id))
            previous=target
        commands={p['command'] for p in path}
        if not {'LEFT','RIGHT'}<=commands:raise ValueError('Route must contain both turn directions')
        for p in tail:
            if np.linalg.norm(np.array(p['position'])-path[-1]['position'])>.05:path.append(p)
        route.update(route=path,length_m=float(np.linalg.norm(np.diff([p['position'] for p in path],axis=0),axis=1).sum()),
                     activities=['left_turn','right_turn','traffic_signals','parking'],
                     allowed_parking_area=[[168.,198.],[183.5,198.],[183.5,220.],[168.,220.]],
                     stop_lines=[s for s in signals.values() if any(p['road_id']==s['road_id'] and p['lane_id']==s['lane_id']
                                  and np.linalg.norm(np.array(p['position'])-s['center'])<6 for p in path)])
    parent=m.pop('sha256')
    m.update(task='long_drive_parking',parent_parking_manifest_sha256=parent,
             features=m['features'],
             split_description='Distinct starts with a shared tour and parking lot; not unseen-road evaluation.')
    m['config']['max_seconds']=900.
    m.update({k:v for k,v in m['routes'][0].items() if k not in ('id','split')})
    m['sha256']=digest(m);dump(output,m)
    return m


if __name__=='__main__':
    c=carla.Client('127.0.0.1',2000);c.set_timeout(10)
    m=freeze_activities(c,'learning/artifacts/parking/benchmark-reverse.json','learning/artifacts/activities/benchmark-parking.json')
    print('Activity routes:',[round(r['length_m']) for r in m['routes']])
    print('Signal counts:',[len(r['stop_lines']) for r in m['routes']])
