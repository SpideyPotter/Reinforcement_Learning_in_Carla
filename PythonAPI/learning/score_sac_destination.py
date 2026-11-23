"""Score saved traces for user-approved destination arrival without bay parking.

This is retrospective rescoring, not a new driving run or policy change.
Original strict-parking reports are preserved.
"""
import argparse
import copy
import json
from pathlib import Path
from .core import dump,digest,read_manifest


def score(rows):
    hold=outside=0.
    reason=rows[-1]['outcome'];arrival=None
    for i,row in enumerate(rows):
        outside=0. if row['inside'] else outside+.1
        if row['collision']:reason='collision';break
        if row['red_violation']:reason='red_light';break
        if outside>1.+1e-8:reason='offroad';break
        arrived=row['completion']>=.95 and row['goal_distance_m']<=2. and row['speed_mps']<.15
        hold=hold+.1 if arrived else 0.
        if hold>=2.-1e-8:reason='destination_reached';arrival=i;break
    prefix=rows[:arrival+1] if arrival is not None else rows
    return dict(success=arrival is not None,outcome=reason,original_parking_outcome=rows[-1]['outcome'],
                completion=prefix[-1]['completion'],arrival_time_s=prefix[-1]['elapsed_s'] if arrival is not None else None,
                goal_distance_m=prefix[-1]['goal_distance_m'],speed_mps=prefix[-1]['speed_mps'],
                collision=any(r['collision'] for r in prefix),red_violation=any(r['red_violation'] for r in prefix),
                speeding_fraction=sum(r['speed_mps']>r['speed_cap_mps']+1/3.6 for r in prefix)/len(prefix))


def group(directory):
    episodes=json.loads((directory/'episodes.json').read_text());result=[]
    for episode in episodes:
        rows=json.loads((directory/(episode['scenario_id']+'-telemetry.json')).read_text())
        result.append(dict(scenario=episode['scenario_id'],**score(rows)))
    return dict(episodes=len(result),successes=sum(r['success'] for r in result),
                mean_completion=sum(r['completion'] for r in result)/len(result),
                mean_speeding_fraction=sum(r['speeding_fraction'] for r in result)/len(result),
                episode_results=result)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args();root=args.run
    m=copy.deepcopy(read_manifest(root/'manifest.json'));parent=m.pop('sha256')
    m.pop('parking_goal',None);m['destination_kind']='road_stop';m['task']='drive_to_destination'
    for route in m['routes']:
        route.pop('parking_goal',None);route['destination_kind']='road_stop'
    m['parent_training_manifest_sha256']=parent
    m['evaluation_goal']='Destination arrival: completion>=95%, distance<=2m, speed<0.15m/s for2s; no bay-footprint requirement'
    m['sha256']=digest(m);dump(root/'destination-only-manifest.json',m)
    epoch=json.loads((root/'bc-selection.json').read_text())['epoch']
    result=dict(method='Retrospective rescoring of all saved episodes; no policy changes or new training',
                user_goal='Parking is optional; reach destination and stop',
                criteria=dict(min_completion=.95,max_goal_distance_m=2.,max_speed_mps=.15,hold_seconds=2.),
                original_strict_parking_report_preserved=True,routes08_09_seen_by_sac=True,
                bc_seen_routes=group(root/f'bc-epoch-{epoch}-validation'),
                sac_seen_routes={str(n):group(root/f'sac-{n}-validation') for n in (50000,100000,200000)},
                bc_update_excluded_routes=group(root/'final-bc'),sac_update_excluded_routes=group(root/'final-sac'))
    dump(root/'destination-only-results.json',result)
    for name,g in [('BC08/09',result['bc_seen_routes']),*[(f'SAC{k}',v) for k,v in result['sac_seen_routes'].items()],
                   ('BC10/11',result['bc_update_excluded_routes']),('SAC10/11',result['sac_update_excluded_routes'])]:
        print(name,'arrivals',g['successes'],'/',g['episodes'],'completion',g['mean_completion'],'speeding',g['mean_speeding_fraction'])


if __name__=='__main__':main()
