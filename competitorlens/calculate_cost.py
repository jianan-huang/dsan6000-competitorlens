"""Conservative instance-time estimate, kept separate from the delayed AWS bill."""
import json
from datetime import datetime,timedelta
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CLOUD=ROOT/'output/competitorlens/cloud'

def main():
    start=json.loads((CLOUD/'project_start.json').read_text())
    stop=json.loads((CLOUD/'master_stop_request.json').read_text())
    worker=json.loads((CLOUD/'model_start.json').read_text())
    began=datetime.fromisoformat(start['started_utc'])
    worker_end=datetime.fromisoformat(worker['workers']['stop_requested_utc'])+timedelta(seconds=120)
    master_end=datetime.fromisoformat(stop['stop_requested_utc'])+timedelta(seconds=120)
    rows=[]
    for i,instance in enumerate(start['instances']):
        ended=master_end if i==0 else worker_end
        rows.append({'role':'master' if i==0 else 'worker','instance_id':instance['id'],
                     'start_utc':began.isoformat(),'stop_request_plus_120s_utc':ended.isoformat(),
                     'estimated_billable_hours_upper':(ended-began).total_seconds()/3600})
    hours=sum(x['estimated_billable_hours_upper'] for x in rows)
    cost={'method':'Existing instance start to stop request plus 120 seconds per node. Include a worst-case 2 vCPU-hour credit charge per instance-hour. Estimate, not an AWS invoice.',
          'region':'us-east-1','currency':'USD','instances':rows,'instance_hours_upper':hours,
          'rates':{'t3_large_linux_per_instance_hour':.0835,'public_ipv4_per_address_hour':.005,
                   'cpu_credit_per_vcpu_hour':.05,'cpu_allowance_per_instance_hour':.10,
                   'gp3_per_gib_month_assumption':.08},
          'base_ec2_usd':hours*.0835,'ipv4_usd':hours*.005,'cpu_credit_max_allowance_usd':hours*.10,
          'runtime_conservative_usd':hours*.1885,
          'existing_gp3_gib':sum(v['size_gib'] for v in start['volumes']),
          'existing_gp3_per_day_30_day_month_usd':sum(v['size_gib'] for v in start['volumes'])*.08/30,
          'excluded':'Retained EBS/S3 storage, request charges, data transfer where applicable, and other lab/course spending. Same-region S3-to-EC2 transfer is free; no new GPU, NAT gateway or paid model endpoint was created.',
          'sources':['https://aws.amazon.com/ec2/pricing/on-demand/','https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/burstable-performance-instances-unlimited-mode-concepts.html','https://aws.amazon.com/vpc/pricing/','https://aws.amazon.com/ebs/pricing/']}
    (CLOUD/'cost_summary.json').write_text(json.dumps(cost,indent=2))
    print(json.dumps({k:cost[k] for k in ['instance_hours_upper','runtime_conservative_usd','existing_gp3_per_day_30_day_month_usd']},indent=2))

if __name__=='__main__':main()
