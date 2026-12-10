"""Time-bound shutdown of only the four explicitly authorized project instances."""
import argparse
import json
import time
from pathlib import Path
import boto3

IDS = ['i-005ddd46c53ea8795', 'i-00ef05c0c4cb76da7', 'i-070f7f381a6279160', 'i-010f2c1ef1f85f104']
p = argparse.ArgumentParser()
p.add_argument('--started', type=float, required=True)
p.add_argument('--log', required=True)
a = p.parse_args()
client = boto3.client('ec2', region_name='us-east-1')
workers_stopped = False
while True:
    elapsed = time.time()-a.started
    if elapsed >= 3600 and not workers_stopped:
        client.stop_instances(InstanceIds=IDS[1:])
        with open(a.log, 'a') as f:
            f.write(json.dumps({'action': 'stop_workers', 'elapsed_seconds': elapsed})+'\n')
        workers_stopped = True
    if elapsed >= 14400:
        client.stop_instances(InstanceIds=IDS)
        with open(a.log, 'a') as f:
            f.write(json.dumps({'action': 'stop_all', 'elapsed_seconds': elapsed})+'\n')
        break
    time.sleep(20)
