"""One-window learned driving demo. Display-only; never records human demonstrations."""
import argparse
import logging
import os
from pathlib import Path
import queue
import time
from datetime import datetime
import carla
import numpy as np
os.environ.setdefault("SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS", "0")
import pygame
from stable_baselines3 import PPO,SAC
from .navigation_view import draw_navigation,draw_result,prepare_streets
from .benchmark import location
from .core import dump


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--model',required=True)
 parser.add_argument('--manifest',default='learning/artifacts/activities/benchmark-parking.json')
 parser.add_argument('--scenario',default='route-00-0');parser.add_argument('--fullscreen',action='store_true')
 parser.add_argument('--seconds',type=float,default=0,help='Bounded display smoke test; starts paused')
 parser.add_argument('--snapshot',help='Optional simulator-camera preview file, not a desktop capture')
 parser.add_argument('--autostart',action='store_true',help='Start driving as soon as the camera is ready')
 parser.add_argument('--pick-route',action='store_true',help='Choose A, B and optional via points on the town map')
 modes=parser.add_mutually_exclusive_group()
 modes.add_argument('--direct',action='store_true',help='Use a direct learned steering/throttle/brake checkpoint without any controller')
 modes.add_argument('--sac',action='store_true',help='Learned SAC steering/signed-pedal model (default)')
 parser.add_argument('--ffb',action='store_true',help='Physical wheel follows applied steering; F arms/disarms')
 args=parser.parse_args()
 args.sac=not args.direct
 log=logging.getLogger('learned-demo');log.setLevel(logging.INFO)
 handler=logging.FileHandler(Path(args.model).parent/'demo.log');log.addHandler(handler)
 pygame.init();env=None;feedback=None;watchdog=None
 try:
  feedback_error=''
  def connect_feedback():
   nonlocal feedback,watchdog,feedback_error
   import sys
   sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'carla_controller'))
   from controller import ReportWatchdog,load_config
   from .recorder_feedback import RecorderFeedback
   try:
    config=load_config(Path(__file__).resolve().parents[2]/'carla_controller/config.json')
    watchdog=ReportWatchdog(config['vid'],config['pid'])
    feedback=RecorderFeedback(config,watchdog)
    feedback_error=''
    print('Wheel follow ready; auto-arms once when driving starts. Center wheel. F toggles/retries; errors do not stop SAC. Force capped at 25%.',flush=True)
   except Exception as exc:
    if watchdog:watchdog.close();watchdog=None
    feedback_error='Wheel unavailable - reconnect USB, F retries'
    print(feedback_error+': '+str(exc),flush=True)
  if args.ffb:connect_feedback()
  model=(SAC if args.sac else PPO).load(args.model,device='cpu')
  if args.sac:
   from .bc_sac import SACDrivingEnv
   env_class=SACDrivingEnv
   if model.action_space.shape!=(2,) or model.observation_space.shape!=(29,):
    raise ValueError('Expected the 29-state, two-action SAC checkpoint')
  elif args.direct:
   from .direct_model import DirectEnv
   env_class=DirectEnv
   if model.action_space.shape!=(3,) or not np.allclose(model.action_space.low,[-1,0,0]):
    raise ValueError('Direct demo requires steering/throttle/brake bounds, expected a learned actuator checkpoint')
  # Desktop-sized borderless window avoids exclusive-fullscreen restore loops.
  screen=pygame.display.set_mode(pygame.display.get_desktop_sizes()[0],pygame.NOFRAME) if args.fullscreen else pygame.display.set_mode((1280,720))
  log.info('DISPLAY borderless=%s size=%s',args.fullscreen,screen.get_size())
  pygame.display.set_caption('Learned SAC driving - destination demo' if args.sac else 'Direct learned driving - BC / RL')
  font=pygame.font.Font(None,28);big=pygame.font.Font(None,90);clock=pygame.time.Clock()
  screen.fill((10,20,30));screen.blit(font.render('Loading trained driving demo...',True,'white'),(30,30));pygame.display.flip()
  template_path=args.manifest
  custom_path=None
  if args.pick_route:
   from .route_picker import RoutePicker
   custom_path=RoutePicker(screen,template_path).run(Path(args.model).parent/'custom-routes')
   if custom_path is None:return
   args.manifest=str(custom_path);args.scenario='custom-0'
  env=env_class(args.manifest,render_view=True)
  prepare_streets(env)
  scenario=next(s for s in env.benchmark['scenarios'] if s['id']==args.scenario)
  driver=model;mode='reset';preview=None;transform=None;info={};outcome='';camera_seen=time.monotonic()
  images=queue.Queue(maxsize=2)
  def receive(image):
   if images.full():
    try:images.get_nowait()
    except queue.Empty:pass
   try:images.put_nowait(image)
   except queue.Full:pass
  running=True;started=time.monotonic();snapshot_saved=False;initial_ffb_arm_pending=bool(args.ffb)
  while running and (not args.seconds or time.monotonic()-started<args.seconds):
   clock.tick(10);keys=set()
   for event in pygame.event.get():
    if event.type==pygame.QUIT:running=False
    if event.type in (pygame.WINDOWFOCUSLOST,pygame.WINDOWMINIMIZED):
     if mode=='driving':
      mode='paused';env.ego.apply_control(carla.VehicleControl(brake=1))
     if feedback:feedback.refresh(False,0)
     log.info('Window focus lost/minimized; feedback disarmed')
    if event.type==pygame.KEYDOWN:keys.add(event.key)
   if pygame.K_ESCAPE in keys:break
   if pygame.K_f in keys and args.ffb and feedback is None:
    connect_feedback()
    keys.discard(pygame.K_f)
   if pygame.K_m in keys and args.pick_route:
    if feedback:feedback.refresh(False,0)
    env.close();env=None
    screen.fill((10,20,30));screen.blit(font.render('Loading route picker...',True,'white'),(30,30));pygame.display.flip()
    custom_path=RoutePicker(screen,template_path).run(Path(args.model).parent/'custom-routes')
    if custom_path is None:break
    args.manifest=str(custom_path)
    env=env_class(args.manifest,render_view=True);prepare_streets(env)
    scenario=env.benchmark['scenarios'][0];driver=model;mode='reset'
   if pygame.K_r in keys:mode='reset'
   if mode=='reset':
    if feedback:feedback.refresh(False,0)
    obs,_=env.reset(options={'scenario':scenario});info={};outcome=''
    while not images.empty():images.get_nowait()
    bp=env.world.get_blueprint_library().find('sensor.camera.rgb')
    for key,value in [('image_size_x','1920'),('image_size_y','1080'),('fov','90')]:bp.set_attribute(key,value)
    camera=env.world.spawn_actor(bp,carla.Transform(carla.Location(x=-7,z=3.5),carla.Rotation(pitch=-16)),attach_to=env.ego)
    env.actors.append(camera);env.sensors.append(camera);camera.listen(receive)
    for _ in range(6):env.frame=env.world.tick()
    env.previous_position=np.array(location(env.ego.get_location()));env.previous_front=env._front();obs=env._observation(None)
    # Wait for the first camera frame before handing control to the user.
    image=images.get(timeout=10)
    pixels=np.frombuffer(image.raw_data,np.uint8).reshape(image.height,image.width,4)
    preview=pygame.surfarray.make_surface(pixels[:,:,:3][:,:,::-1].swapaxes(0,1));transform=image.transform
    camera_seen=time.monotonic()
    mode='driving' if args.autostart or args.pick_route else 'ready';log.info('%s %s; FFB OFF',mode.upper(),args.scenario)
   if pygame.K_RETURN in keys and mode=='ready':mode='driving'
   if pygame.K_p in keys and mode in ('driving','paused'):mode='paused' if mode=='driving' else 'driving'
   if mode=='driving':
    action,_=driver.predict(obs);obs,_,done,truncated,info=env.step(action)
    if done or truncated:
     outcome=info['outcome'];mode='finished';log.info('FINISHED %s',outcome)
     env.ego.apply_control(carla.VehicleControl(brake=1))
     if custom_path:
      dump(custom_path.parent/('result-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.json'),
           dict(model=str(Path(args.model).resolve()),manifest=str(custom_path.resolve()),
                exploratory=True,driver='direct learned actuators',final_info=info))
   latest=None
   while not images.empty():
    try:latest=images.get_nowait()
    except queue.Empty:break
   if latest:
    pixels=np.frombuffer(latest.raw_data,np.uint8).reshape(latest.height,latest.width,4)
    preview=pygame.surfarray.make_surface(pixels[:,:,:3][:,:,::-1].swapaxes(0,1));transform=latest.transform
    camera_seen=time.monotonic()
   if mode!='driving':camera_seen=time.monotonic()
   elif time.monotonic()-camera_seen>2:
    mode='paused';env.ego.apply_control(carla.VehicleControl(brake=1));log.error('Camera stalled; demo paused')
   auto_arm=initial_ffb_arm_pending and mode=='driving'
   if auto_arm:
    initial_ffb_arm_pending=False
    log.info('Initial wheel follow arm attempt; FFB failure does not stop SAC')
   if feedback:
    feedback.refresh(mode=='driving',info.get('speed_mps',0)*3.6,
                     toggle=auto_arm or pygame.K_f in keys,target_degrees=float(env.ego.get_control().steer)*400.)
   ffb_label=('FFB FOLLOW ON' if feedback.enabled else 'F: wheel follow OFF') if feedback else 'FFB OFF'
   if feedback_error:ffb_label=feedback_error
   if feedback and (feedback.error or feedback.warning):ffb_label=feedback.error or feedback.warning
   screen.fill((10,20,30))
   if preview:screen.blit(pygame.transform.scale(preview,screen.get_size()),(0,0))
   if transform:draw_navigation(screen,env,transform,font,mode)
   lines=[f'{"LEARNED SAC 200K" if args.sac else "DIRECT LEARNED DRIVER"} | {mode.upper()} | {args.scenario}',
          'Learned steering / throttle / brake',
          'Enter: start | P: pause | R: reset | M: pick route | Esc: quit' if args.pick_route else 'Enter: start | P: pause | R: reset | Esc: quit',
          ffb_label,
          'DEMO ONLY - no human demonstrations are recorded']
   for i,line in enumerate(lines):screen.blit(font.render(line,True,'white',(10,20,30)),(16,14+i*29))
   speed=big.render(str(round(info.get('speed_mps',0)*3.6)),True,'white',(10,20,30));screen.blit(speed,(20,screen.get_height()-100))
   if mode=='finished':
    if outcome=='success' and env.manifest.get('destination_kind')=='road_stop':
     label=big.render('ARRIVED AT B - STOPPED',True,'white',(12,100,45));screen.blit(label,((screen.get_width()-label.get_width())//2,screen.get_height()//2))
    else:draw_result(screen,outcome,False,demo=True)
   pygame.display.flip()
   if args.snapshot and preview is not None and not snapshot_saved:
    pygame.image.save(screen,args.snapshot);snapshot_saved=True
 finally:
  if feedback:feedback.close()
  if watchdog:watchdog.close()
  if env:env.close()
  pygame.quit();handler.close();log.removeHandler(handler)


if __name__=='__main__':main()
