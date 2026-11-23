"""Closed-loop, camera + speed/navigation PilotNet evaluation against saved state BC/SAC trials."""
import argparse
import copy
from datetime import datetime
import io
import json
from pathlib import Path
import queue
import time
import carla
import numpy as np
from PIL import Image
import torch
from .fusion_pilotnet import FusionPilotNet as PilotNet, navigation_input
from .direct_model import DirectEnv
from .environment import DrivingEnv
from .core import read_manifest,digest,dump
from .state_workflow import run_scenarios
from .metrics import aggregate,summarize_episode
from .score_sac_destination import score


class CameraEnv(DirectEnv):
    def __init__(self,*args,**kwargs):
        self.camera_ready=False
        super().__init__(*args,render_view=True,**kwargs)
    def _image(self,frame):
        return DrivingEnv._image(self,frame) if self.camera_ready else None
    def reset(self,**kwargs):
        self.camera_ready=False
        obs,info=super().reset(**kwargs)
        self.images=queue.Queue()
        bp=self.world.get_blueprint_library().find('sensor.camera.rgb')
        for key,value in [('image_size_x','640'),('image_size_y','360'),('fov','90'),('sensor_tick','0'),('motion_blur_intensity','0')]:
            if bp.has_attribute(key):bp.set_attribute(key,value)
        sensor=self.world.spawn_actor(bp,carla.Transform(carla.Location(x=1.5,z=1.65)),attach_to=self.ego)
        self.actors.append(sensor);self.sensors.append(sensor);sensor.listen(self.images.put)
        self.camera_ready=True
        # Braked camera warmup; scenario elapsed time and signal offset remain zero.
        for _ in range(2):self._lights_at(0);self.frame=self.world.tick()
        self._image(self.frame)
        self.previous_position=np.array([self.ego.get_location().x,self.ego.get_location().y,self.ego.get_location().z])
        self.previous_front=self._front();info['frame']=self.frame
        return self._observation(None),info


class CameraPolicy:
    def __init__(self,env,path):
        self.env=env;self.device='cuda' if torch.cuda.is_available() else 'cpu'
        checkpoint=torch.load(path,map_location=self.device,weights_only=False)
        self.model=PilotNet().to(self.device);self.model.load_state_dict(checkpoint['model']);self.model.eval()
    def predict(self,observation,deterministic=True):
        # Use only the speed/navigation whitelist from the state observation. Match reconstruction JPEG encoding.
        image=Image.fromarray(self.env.latest_rgb)
        encoded=io.BytesIO();image.save(encoded,format='JPEG',quality=95,subsampling=0);encoded.seek(0)
        with Image.open(encoded) as decoded:
            rgb=np.asarray(decoded.resize((200,66),Image.Resampling.BILINEAR)).copy().transpose(2,0,1)
        with torch.no_grad():action=self.model.controls((torch.from_numpy(rgb[None]).to(self.device),torch.from_numpy(navigation_input(observation)[None]).to(self.device)))[0].cpu().numpy()
        return action,None


def earlier(directory,scenarios):
    episodes=[]
    for scenario in scenarios:
        rows=json.loads((directory/(scenario['id']+'-telemetry.json')).read_text());scored=score(rows)
        if scored['success']:
            rows=[r for r in rows if r['elapsed_s']<=scored['arrival_time_s']]
            rows[-1]=dict(rows[-1],outcome='success')
        ep=summarize_episode(rows,scenario,directory.name);ep.update(route_id=scenario['route_id'],split=scenario['split']);episodes.append(ep)
    return dict(summary=aggregate(episodes),episodes=episodes,method='Saved original traces rescored under destination-only goal; no fresh rerun')


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    root=Path('learning/artifacts/activities/bc-sac-20261122-155742');env=None;start=time.monotonic()
    def status(phase,**extra):dump(args.out/'status.json',dict(phase=phase,wall_seconds=time.monotonic()-start,**extra))
    try:
        torch.set_num_threads(2)
        manifest=copy.deepcopy(read_manifest(root/'destination-only-manifest.json'));parent=manifest.pop('sha256')
        manifest.update(action_mode='steer_throttle_brake',parent_evaluation_manifest_sha256=parent)
        manifest['sha256']=digest(manifest);dump(args.out/'manifest.json',manifest)
        scenarios=[s for s in manifest['scenarios'] if s['route_id'] in ('route-08','route-09')]
        assert len(scenarios)==6
        status('evaluating',scenarios=[s['id'] for s in scenarios])
        env=CameraEnv(args.out/'manifest.json');policy=CameraPolicy(env,args.model)
        episodes=run_scenarios(env,scenarios,args.out/'pilotnet',policy,model_id='PilotNet camera + speed/navigation learned steering/throttle/brake')
        env.close();env=None
        selected=json.loads((root/'bc-selection.json').read_text())['epoch']
        comparison=dict(pilotnet=dict(summary=aggregate(episodes),episodes=episodes,method='Fresh closed-loop camera + speed/navigation CARLA run'),
            image_only_pilotnet=json.loads(Path('learning/artifacts/activities/pilotnet-eval-20261123-002219/comparison.json').read_text())['pilotnet'],
            state_bc=earlier(root/f'bc-epoch-{selected}-validation',scenarios),
            state_sac_200k=earlier(root/'sac-200000-validation',scenarios),
            model=str(args.model.resolve()),scenario_ids=[s['id'] for s in scenarios],
            comparison_notes=['Same Town02 routes, seeds, signal offsets, 0.1-second actions and destination-stop goal; precise bay parking not required.',
                'PilotNet routes08/09 were used only for offline validation and checkpoint selection, not gradient updates.',
                'Earlier SAC replay includes routes08/09; its results are seen-route, unlike PilotNet gradient holdout.',
                'Fusion PilotNet sees camera, speed and navigation geometry only; state BC/SAC additionally receive privileged perception features.',
                'Fusion network predicts steering and signed pedal; no driving controller or perception-answer inputs.',
                'Fresh PilotNet episodes use a 640x360 forward camera matching training geometry/JPEG preprocessing; two braked camera warmup ticks precede timing.',
                'Earlier policy traces are retrospectively rescored to the accepted destination-only goal, not rerun.'])
        dump(args.out/'comparison.json',comparison);status('complete',summary=aggregate(episodes))
        print('COMPARISON',json.dumps(comparison),flush=True)
    except BaseException as exc:status('failed',error=str(exc));raise
    finally:
        if env:env.close()


if __name__=='__main__':main()
