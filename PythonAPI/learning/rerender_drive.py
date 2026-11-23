"""Reconstruct one recorded human drive with one forward RGB camera.

Images are synthetic reconstructions, not recovered original recordings.
No controls are replayed to drive the vehicle: physics is disabled and saved
poses are rendered. Labels remain the original human actions.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import queue
import time

import carla
import numpy as np
from PIL import Image

from .core import dump,read_manifest,digest
from .signal_timing import signal_phase


def state_pose(index,route,telemetry):
    if index==0:
        # Exact settled pre-first-action pose was not recorded. Exclude its label.
        return dict(position=[route['start']['x'],route['start']['y'],telemetry[0]['position'][2]],
                    yaw=route['start']['yaw'],approximate_initial_pose=True)
    row=telemetry[index-1]
    return dict(position=row['position'],yaw=row['yaw'],approximate_initial_pose=False)


def signal_seconds(index):return max(0.,index*.1-.05)


def training_eligible(index,row):
    return index>0 and row['action'][2]>=0 and row['observation'][28]<.5


def rerender(source,manifest_path,output,limit=None):
    started=time.perf_counter()
    if limit is not None and limit<1:raise ValueError('Limit must be positive')
    source=Path(source);output=Path(output)
    manifest=read_manifest(manifest_path)
    data=json.loads(source.read_text())
    if not data.get('accepted') or data.get('outcome')!='success':raise ValueError('Choose an accepted successful drive')
    if data['manifest_sha256']!=manifest['sha256']:raise ValueError('Recording manifest differs')
    if manifest['config']['npc_count']!=0:raise ValueError('NPC reconstruction is not implemented; refusing an incomplete scene')
    route=next(r for r in manifest['routes'] if r['id']==data['scenario']['route_id'])
    telemetry_path=source.with_name(source.name.replace('-transitions.json','-telemetry.json'))
    telemetry=json.loads(telemetry_path.read_text());rows=data['transitions']
    if len(rows)!=len(telemetry):raise ValueError('Telemetry/transition length mismatch')
    for i,row in enumerate(rows):
        if telemetry[i]['frame']!=row['next_frame']:raise ValueError('Telemetry frame mismatch')
        if i and (rows[i-1]['next_frame']!=row['frame'] or rows[i-1]['next_observation']!=row['observation']):
            raise ValueError('Discontinuous source sequence')
    count=min(len(rows),limit) if limit else len(rows)
    output.mkdir(parents=True,exist_ok=False);(output/'images').mkdir()
    camera_pose=carla.Transform(carla.Location(x=1.5,z=1.65))
    metadata=dict(schema_version=1,complete=False,synthetic_reconstruction=True,
                  label_source='original human actions; no generated/expert controls',
                  source_file=str(source.resolve()),telemetry_file=str(telemetry_path.resolve()),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  source_manifest_sha256=manifest['sha256'],scenario=data['scenario'],
                  transitions_requested=count,source_transitions=len(rows),
                  camera=dict(count=1,width=640,height=360,fov=90,x=1.5,y=0,z=1.65,pitch=0,yaw=0,roll=0,
                              motion_blur_intensity=0,encoding='JPEG quality 95; no resize/crop/YUV conversion yet'),
                  pose_assumptions=['Pitch and roll zero: not present in recorded telemetry.',
                                    'Initial settled pose unavailable; transition zero excluded from training eligibility.',
                                    'Weather and traffic-light phases reconstructed; exposure and other original visual effects not recovered.'],
                  ticks_per_pose=2)
    metadata['training_eligibility_rule']='Known pre-action pose and forward requested/observed gear; no idle filtering at reconstruction stage'
    dump(output/'metadata.json',metadata)
    client=carla.Client('127.0.0.1',2000);client.set_timeout(30)
    world=client.get_world()
    if world.get_map().name.split('/')[-1]!=manifest['config']['town']:world=client.load_world(manifest['config']['town'])
    if digest(world.get_map().to_opendrive())!=manifest['map_sha256']:raise ValueError('Map differs from recording')
    original=world.get_settings();weather=world.get_weather()
    if original.synchronous_mode:raise RuntimeError('Another synchronous owner may be active; stop it before reconstruction')
    world.wait_for_tick(10)
    vehicles=list(world.get_actors().filter('vehicle.*'))
    if vehicles:raise RuntimeError('World contains vehicles; refusing to alter another session')
    lights=sorted(world.get_actors().filter('traffic.traffic_light'),key=lambda a:a.get_opendrive_id())
    light_original=[(l,l.get_state(),l.is_frozen()) for l in lights]
    groups=[];seen=set();last_states={}
    for light in lights:
        if light.id in seen:continue
        group=sorted(light.get_group_traffic_lights(),key=lambda a:a.get_opendrive_id()) or [light]
        groups.append(group);seen.update(a.id for a in group)
    actors=[];camera=None;images=queue.Queue();pending={};render_frames={};pose_errors=[];written=0
    def lights_at(index):
        for group in groups:
            for arm,light in enumerate(group):
                state,_=signal_phase(signal_seconds(index),data['scenario']['light_offset_s'],arm,len(group),data['scenario']['kind']=='red_light')
                if last_states.get(light.id)!=state:
                    light.set_state(getattr(carla.TrafficLightState,state.capitalize()));last_states[light.id]=state
    stream=(output/'frames.jsonl').open('x',encoding='utf-8')
    render_started=None
    def consume():
        nonlocal written
        while True:
            try:image=images.get_nowait()
            except queue.Empty:break
            item=pending.pop(image.frame,None)
            if item is None:continue
            index,pose,expected=item
            actual=image.transform
            position_error=actual.location.distance(expected.location)
            yaw_error=abs((actual.rotation.yaw-expected.rotation.yaw+180)%360-180)
            if position_error>.03 or yaw_error>.1:
                raise RuntimeError(f'Camera/pose mismatch for state {index}: {position_error:.3f}m, {yaw_error:.3f}deg')
            pixels=np.frombuffer(image.raw_data,np.uint8).reshape(image.height,image.width,4)
            filename=f'images/{index:06d}.jpg'
            Image.fromarray(pixels[:,:,:3][:,:,::-1]).save(output/filename,quality=95,subsampling=0)
            render_frames[index]=image.frame;pose_errors.append(position_error);written+=1
            record=dict(state_index=index,image=filename,render_frame=image.frame,
                        source_frame=rows[0]['frame'] if index==0 else rows[index-1]['next_frame'],
                        pose=pose,signal_schedule_seconds=signal_seconds(index),camera_position_error_m=position_error,
                        camera_yaw_error_deg=yaw_error,synthetic_reconstruction=True)
            stream.write(json.dumps(record)+'\n')
            if written%100==0:
                elapsed=time.perf_counter()-render_started;rate=written/elapsed
                status=dict(phase='rendering',images_saved=written,images_target=count+1,
                            images_per_second=rate,remaining_seconds_estimate=(count+1-written)/rate)
                dump(output/'status.json',status);stream.flush()
                print(json.dumps(status),flush=True)
    try:
        settings=world.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=.05;settings.no_rendering_mode=False
        world.apply_settings(settings)
        world.set_weather(getattr(carla.WeatherParameters,manifest['config']['weather']))
        for light,_,_ in light_original:light.freeze(True)
        bp=world.get_blueprint_library().find(manifest['config']['vehicle']);bp.set_attribute('role_name','learning_rerender_ego')
        pose=state_pose(0,route,telemetry)
        vehicle=world.try_spawn_actor(bp,carla.Transform(carla.Location(*pose['position'])+carla.Location(z=.5),carla.Rotation(yaw=pose['yaw'])))
        if vehicle is None:raise RuntimeError('Reconstruction vehicle could not spawn')
        actors.append(vehicle);vehicle.set_simulate_physics(False)
        vehicle.set_transform(carla.Transform(carla.Location(*pose['position']),carla.Rotation(yaw=pose['yaw'])))
        bp=world.get_blueprint_library().find('sensor.camera.rgb')
        for name,value in [('image_size_x',640),('image_size_y',360),('fov',90),('sensor_tick',0.),('motion_blur_intensity',0.)]:
            if bp.has_attribute(name):bp.set_attribute(name,str(value))
        camera=world.spawn_actor(bp,camera_pose,attach_to=vehicle);actors.append(camera);camera.listen(images.put)
        lights_at(0)
        for _ in range(10):world.tick()
        while not images.empty():images.get_nowait()
        render_started=time.perf_counter()
        for index in range(count+1):
            pose=state_pose(index,route,telemetry)
            transform=carla.Transform(carla.Location(*pose['position']),carla.Rotation(yaw=pose['yaw']))
            vehicle.set_transform(transform);lights_at(index)
            world.tick()  # settle capture history at this pose
            frame=world.tick()
            expected=carla.Transform(transform.transform(carla.Location(x=1.5,z=1.65)),carla.Rotation(yaw=pose['yaw']))
            pending[frame]=(index,pose,expected)
            consume()
        for _ in range(8):world.tick();consume()
        deadline=time.perf_counter()+15
        while pending and time.perf_counter()<deadline:
            consume();time.sleep(.02)
        if pending:raise RuntimeError(f'Missing exact RGB frames for {len(pending)} reconstructed states')
        with (output/'transitions.jsonl').open('x',encoding='utf-8') as index_file:
            for i,row in enumerate(rows[:count]):
                record=dict(source_transition_index=i,source_frame=row['frame'],source_next_frame=row['next_frame'],
                            image=f'images/{i:06d}.jpg',next_image=f'images/{i+1:06d}.jpg',
                            render_frame=render_frames[i],next_render_frame=render_frames[i+1],
                            action=row['action'],raw_throttle=row['raw_throttle'],raw_brake=row['raw_brake'],
                            observation=row['observation'],next_observation=row['next_observation'],
                            reward=row['reward'],terminated=row['terminated'],truncated=row['truncated'],
                            source_split=data['scenario']['split'],training_eligible=training_eligible(i,row),
                            synthetic_reconstruction=True)
                index_file.write(json.dumps(record)+'\n')
        elapsed=time.perf_counter()-render_started
        metadata.update(complete=True,limited_smoke_test=bool(limit),images=written,transitions=count,
                        training_eligible_transitions=sum(training_eligible(i,row) for i,row in enumerate(rows[:count])),render_seconds=elapsed,
                        render_images_per_second=written/elapsed,total_wall_seconds=time.perf_counter()-started,
                        max_camera_position_error_m=max(pose_errors),
                        image_bytes=sum(p.stat().st_size for p in (output/'images').glob('*.jpg')),
                        completed_at=datetime.now().astimezone().isoformat())
        dump(output/'metadata.json',metadata);dump(output/'status.json',dict(phase='complete',**metadata))
        print('RERENDER COMPLETE:',json.dumps(metadata),flush=True)
        return metadata
    except BaseException as exc:
        dump(output/'status.json',dict(phase='failed',error=str(exc),images_saved=written));raise
    finally:
        stream.close()
        if camera and camera.is_alive:camera.stop()
        for actor in reversed(actors):
            if actor.is_alive:actor.destroy()
        for light,state,frozen in light_original:
            light.set_state(state);light.freeze(frozen)
        world.set_weather(weather);world.apply_settings(original)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--manifest',type=Path,default=Path('learning/artifacts/activities/benchmark-parking.json'))
    parser.add_argument('--limit',type=int,help='Small bounded smoke test; never marked a full drive')
    args=parser.parse_args();rerender(args.source,args.manifest,args.out,args.limit)


if __name__=='__main__':main()
