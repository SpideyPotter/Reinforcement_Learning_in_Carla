"""Fresh BC-to-SAC route test recorded from CARLA camera/HUD, never the desktop."""
import argparse
import os
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
from pathlib import Path
import json
import queue
import time
import carla
import imageio.v2 as imageio
import numpy as np
import pygame
from stable_baselines3 import SAC
from .bc_sac import SACDrivingEnv
from .navigation_view import draw_navigation,prepare_streets
from .metrics import summarize_episode
from .core import dump


class VideoEnv(SACDrivingEnv):
    def __init__(self,*args,**kwargs):
        self.camera_ready=False
        super().__init__(*args,render_view=True,**kwargs)
    def _image(self,frame):
        if not self.camera_ready:return None
        while True:
            image=self.images.get(timeout=10)
            if image.frame<frame:continue
            if image.frame!=frame:raise RuntimeError(f'Camera frame mismatch: {image.frame} != {frame}')
            self.camera_transform=image.transform
            self.latest_rgb=np.frombuffer(image.raw_data,np.uint8).reshape(image.height,image.width,4)[:,:,:3][:,:,::-1].copy()
            return None
    def reset(self,**kwargs):
        self.camera_ready=False
        obs,info=super().reset(**kwargs)
        self.images=queue.Queue()
        bp=self.world.get_blueprint_library().find('sensor.camera.rgb')
        for key,value in [('image_size_x','1280'),('image_size_y','720'),('fov','90')]:bp.set_attribute(key,value)
        camera=self.world.spawn_actor(bp,carla.Transform(carla.Location(x=-7,z=3.5),carla.Rotation(pitch=-16)),attach_to=self.ego)
        self.actors.append(camera);self.sensors.append(camera);camera.listen(self.images.put);self.camera_ready=True
        for _ in range(2):self._lights_at(0);self.frame=self.world.tick()
        self._image(self.frame)
        p=self.ego.get_location();self.previous_position=np.array([p.x,p.y,p.z]);self.previous_front=self._front()
        return self._observation(None),dict(info,frame=self.frame)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--scenario',default='route-10-0');args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);env=None;writer=None;rows=[];frames=0;started=time.monotonic()
    modelpath=Path('learning/artifacts/activities/bc-sac-20261122-155742/sac-200000.zip')
    manifest=Path('learning/artifacts/activities/bc-sac-20261122-155742/destination-only-manifest.json')
    try:
        pygame.init();surface=pygame.Surface((1280,720));font=pygame.font.Font(None,25);big=pygame.font.Font(None,62)
        model=SAC.load(modelpath,device='cpu');env=VideoEnv(manifest);prepare_streets(env)
        scenario=next(s for s in env.benchmark['scenarios'] if s['id']==args.scenario)
        obs,reset=env.reset(options={'scenario':scenario});lastframe=reset['frame']
        video=args.out/'bc-to-sac-test.mp4';writer=imageio.get_writer(str(video),fps=10,codec='libx264',quality=8,pixelformat='yuv420p',macro_block_size=16)
        def record(info,mode):
            nonlocal frames
            surface.blit(pygame.surfarray.make_surface(env.latest_rgb.swapaxes(0,1)),(0,0))
            draw_navigation(surface,env,env.camera_transform,font,mode)
            lines=['BC -> SAC | SEED 1 | 200,000 STEPS',f"HELD-OUT {args.scenario} | {info.get('completion',0):.1%} complete | {info.get('elapsed_s',0):.1f}s",'Learned steering, throttle and brake | FFB OFF', 'Best-performing seed shown; other BC->SAC seeds failed.']
            for i,line in enumerate(lines):surface.blit(font.render(line,True,'white',(10,20,30)),(16,12+i*26))
            surface.blit(big.render(str(round(info.get('speed_mps',0)*3.6))+' km/h',True,'white',(10,20,30)),(20,650))
            if mode=='finished':
                label='DESTINATION REACHED - STOPPED' if info['outcome']=='success' else 'TEST FAILED: '+info['outcome'].upper()
                rendered=big.render(label,True,'white',(20,80,40));surface.blit(rendered,((1280-rendered.get_width())//2,340))
            writer.append_data(pygame.surfarray.array3d(surface).swapaxes(0,1));frames+=1
        record({},'ready')
        while True:
            action,_=model.predict(obs,deterministic=True);obs,_,done,truncated,info=env.step(action)
            assert info['frame']-lastframe==2;lastframe=info['frame'];rows.append(info);record(info,'driving')
            if len(rows)%200==0:
                dump(args.out/'status.json',dict(phase='recording',decisions=len(rows),completion=info['completion'],elapsed_s=info['elapsed_s'],wall_seconds=time.monotonic()-started))
            if done or truncated:break
        for _ in range(30):record(info,'finished')
        writer.close();writer=None
        dump(args.out/'telemetry.json',rows);dump(args.out/'episode.json',summarize_episode(rows,scenario,'BC to SAC seed1 200k fresh video test'))
        dump(args.out/'status.json',dict(phase='complete',video=str(video.resolve()),frames=frames,fps=10,duration_seconds=frames/10,outcome=info['outcome'],completion=info['completion'],ffb=False,desktop_capture=False,model=str(modelpath.resolve()),wall_seconds=time.monotonic()-started))
        print('VIDEO COMPLETE',info['outcome'],video,flush=True)
    finally:
        if writer:writer.close()
        if env:env.close()
        pygame.quit()


if __name__=='__main__':main()
