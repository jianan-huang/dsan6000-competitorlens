"""Use the existing SSH key and instance roles; no cloud credentials on this Mac."""
import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
KEY=Path(os.environ.get('COMPETITORLENS_SSH_KEY',str(Path.home()/'.ssh/dsan6000.pem')))

def ssh(host, command, script=None, check=True):
    r=subprocess.run(['ssh','-i',str(KEY),'-o','BatchMode=yes','-o','ConnectTimeout=15',
                      '-o','StrictHostKeyChecking=accept-new','ubuntu@'+host,command],
                     input=script,text=True,capture_output=True)
    if check and r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    return r

def scp(host, files, destination):
    subprocess.run(['scp','-i',str(KEY),'-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new',
                    *[str(x) for x in files],'ubuntu@'+host+':'+destination],check=True,capture_output=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',required=True);p.add_argument('--inventory',action='store_true')
    a=p.parse_args()
    code='''import boto3,json
c=boto3.client('ec2',region_name='us-east-1')
out=[]
for r in c.describe_instances()['Reservations']:
 for i in r['Instances']:
  out.append({k:i.get(k) for k in ['InstanceId','InstanceType','PublicIpAddress','PrivateIpAddress','State','LaunchTime','Placement','BlockDeviceMappings','Tags']})
print(json.dumps(out,default=str))
'''
    r=ssh(a.host,'python3 -',code)
    print(r.stdout)
