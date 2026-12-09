"""CloudShell driver for one bounded C/E6 18-run job; default is READ-ONLY.

No credentials, IAM roles, SSH keys, or inbound-rule changes are created.
Launch requires --launch, --bundle and an explicit --budget-usd. A stopped
instance retains billable EBS; this program deliberately never deletes it.
The shutdown timer starts only when cloud-init executes, so the caller must
monitor EC2 and stop the instance if bootstrap fails or the deadline passes.
Neither the estimate nor this timer is a hard AWS billing cap.
Both protocols use the recorded no-V3 confirmation. The frozen data bundle is
unchanged: this driver generates the new bootstrap outside the input archive.
CUDA and CPU are explicit choices; both use a new project-specific environment
with B's torch 2.5.1 / NumPy 1.26.4 / SciPy 1.14.1 versions.

Official image/activation source (checked 2026-11-25):
https://docs.aws.amazon.com/dlami/latest/devguide/aws-deep-learning-x86-gpu-pytorch-2.10-ubuntu-24-04.html
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import tarfile
import time
import uuid
import zlib


PROJECT = "SelectionRepairC-E6"
BUCKET_PREFIX = "selection-repair-c-e6-"
INSTANCE_NAME = "selection-repair-c-e6"
INSTANCE_TYPE = "g5.xlarge"
SSM_IMAGE = "/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.10-ubuntu-24.04/latest/ami-id"
CPU_INSTANCE_TYPE = "c6i.xlarge"
CPU_SSM_IMAGE = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
MAX_MINUTES = 150
TRAIN_SECONDS = 7200
STORAGE_RESERVE_HOURS = 24
OTHER_COST_RESERVE_USD = 1.0  # Allowance for IP, S3 and transfer; not a quoted rate.
TEXT_V2_CONFIRMATION = (
    "User relayed Xinyi confirmation 2026-11-25: no approved V3; full V2 prompts "
    "and simulator v2.1 frozen; calibration "
    "629079c179477bd4ac530475f82e9b5288151de664cb534ebc889dd487d30471; "
    "verified_hashes c0a286042e0a509fe9498177048e9c2395593e9219e31415150301ab1061b685."
)
RUNTIME_PYTHON = "/opt/selection-repair-c/venv/bin/python"


def registered_run_ids():
    return [f"{protocol}__{arm}__pointnet2__seed{seed}" for seed in (0, 1, 2)
            for protocol in ("text", "click") for arm in ("b_dino", "a_no_dino", "sim")]


def validate_run_selection(value):
    """Require an audited completion ledger and its exact registered complement."""
    allowed = registered_run_ids()
    if value.get("version") != 1 or not re.fullmatch(r"[0-9a-f]{32}", value.get("source_job_id", "")):
        raise ValueError("Selection needs version 1 and the original job ID")
    if not re.fullmatch(r"[0-9a-f]{64}", value.get("source_plan_sha256", "")):
        raise ValueError("Selection needs the original plan SHA-256")
    completed, remaining = value.get("completed_run_ids"), value.get("run_ids")
    for ids in (completed, remaining):
        if (not isinstance(ids, list) or any(not isinstance(x, str) or x not in allowed for x in ids)
                or len(ids) != len(set(ids)) or ids != [x for x in allowed if x in ids]):
            raise ValueError("Selection IDs must be unique registered runs in original order")
    if not remaining or remaining != [x for x in allowed if x not in completed]:
        raise ValueError("Remaining runs must be the nonempty exact complement of completed runs")
    audits = value.get("completion_audits")
    if not isinstance(audits, dict) or set(audits) != set(completed):
        raise ValueError("Every completed run requires its audited completion evidence")
    for audit in audits.values():
        if (not isinstance(audit, dict) or audit.get("status") != "complete" or audit.get("updates") != 4000
                or any(not re.fullmatch(r"[0-9a-f]{64}", audit.get(key, ""))
                       for key in ("audit_sha256", "results_sha256", "checkpoint_sha256"))):
            raise ValueError("Completion evidence must identify complete 4000-step artifacts")
    return value


def load_run_selection(path):
    value = validate_run_selection(json.loads(Path(path).read_text()))
    return {**value, "selection_sha256": _sha(path)}


def _write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _sha(path):
    # CloudShell may have Python 3.9; hashlib.file_digest requires 3.11.
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _session(region):
    import boto3
    return boto3.Session(region_name=region)


def _hourly_or_monthly_rate(client, service, filters, unit):
    rates = []
    request = {"ServiceCode": service, "Filters": [
        {"Type": "TERM_MATCH", "Field": k, "Value": v} for k, v in filters.items()], "MaxResults": 100}
    while True:
        response = client.get_products(**request)
        for raw in response["PriceList"]:
            for term in json.loads(raw).get("terms", {}).get("OnDemand", {}).values():
                for dimension in term["priceDimensions"].values():
                    if dimension["unit"] == unit:
                        amount = float(dimension["pricePerUnit"]["USD"])
                        if amount > 0:
                            rates.append(amount)
        if not response.get("NextToken"):
            break
        request["NextToken"] = response["NextToken"]
    if not rates:
        raise RuntimeError(f"No positive on-demand price found for {filters}")
    return max(rates)


def _has_external_ingress(group):
    return any(p.get("IpRanges") or p.get("Ipv6Ranges") or p.get("PrefixListIds")
               or any(g.get("GroupId") != group["GroupId"] for g in p.get("UserIdGroupPairs", []))
               for p in group.get("IpPermissions", []))


def _credential_lifetime(session, minimum_seconds=None):
    """Refresh credentials without disclosing them; refuse unknown STS expiry."""
    credentials = session.get_credentials()
    frozen = credentials.get_frozen_credentials()
    expiry = getattr(credentials, "_expiry_time", None)
    remaining = (expiry - datetime.now(timezone.utc)).total_seconds() if expiry else None
    error = None
    if frozen.token and remaining is None:
        error = "Temporary credential expiry is unknown; cannot guarantee result-upload URLs for the bounded job"
    elif remaining is not None and remaining < (minimum_seconds if minimum_seconds is not None else (MAX_MINUTES + 10) * 60):
        error = "Temporary credentials expire before the job/upload deadline; do not launch with these presigned URLs"
    return expiry, remaining, error


def _on_demand_quota(client, compute):
    code, name = (("L-1216C47A", "Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances")
                  if compute == "cpu" else ("L-DB2E81BA", "Running On-Demand G and VT instances"))
    quota = client.get_service_quota(ServiceCode="ec2", QuotaCode=code)["Quota"]
    if quota.get("QuotaCode") != code or quota.get("QuotaName") != name:
        raise RuntimeError("Requested quota code/name mismatch; no launch")
    return quota


def inspect(region, session=None, *, compute="cuda", renewable_control=False):
    """Only AWS describe/get/list APIs. Insufficient quota is a reported blocker."""
    session = session or _session(region)
    if compute not in ("cpu", "cuda"):
        raise ValueError("Explicit cpu or cuda compute is required")
    if renewable_control and compute != "cpu":
        raise ValueError("Renewable control currently supports explicit CPU only")
    instance_type = CPU_INSTANCE_TYPE if compute == "cpu" else INSTANCE_TYPE
    image_parameter = CPU_SSM_IMAGE if compute == "cpu" else SSM_IMAGE
    ec2 = session.client("ec2")
    sq = session.client("service-quotas")
    quota = _on_demand_quota(sq, compute)
    quota_name = quota["QuotaName"]
    states = ["pending", "running", "stopping", "stopped"]
    instances = [i for page in ec2.get_paginator("describe_instances").paginate(
        Filters=[{"Name": "instance-state-name", "Values": states}])
        for r in page["Reservations"] for i in r["Instances"]]
    families = ("a", "c", "d", "h", "i", "m", "r", "t", "z") if compute == "cpu" else ("g", "vt")
    gpu = [i for i in instances if i["InstanceType"].split(".")[0].startswith(families)]
    types = sorted({instance_type, *(i["InstanceType"] for i in gpu)})
    descriptions = ec2.describe_instance_types(InstanceTypes=types)["InstanceTypes"]
    vcpus = {d["InstanceType"]: d["VCpuInfo"]["DefaultVCpus"] for d in descriptions}
    used = sum(vcpus[i["InstanceType"]] for i in gpu
               if i["State"]["Name"] != "stopped" and i.get("InstanceLifecycle") != "spot")
    active_ours = [i["InstanceId"] for i in instances if i["State"]["Name"] != "stopped"
                   and {"Key": "Project", "Value": PROJECT} in i.get("Tags", [])]
    ami = session.client("ssm").get_parameter(Name=image_parameter)["Parameter"]["Value"]
    owners = ["099720109477"] if compute == "cpu" else ["amazon"]
    images = ec2.describe_images(ImageIds=[ami], Owners=owners)["Images"]
    if len(images) != 1 or images[0].get("State") != "available":
        raise RuntimeError("SSM image is not available from the expected official publisher")
    image = images[0]
    if image.get("ProductCodes") or image["Architecture"] != "x86_64":
        raise RuntimeError("Unexpected marketplace product or image architecture")
    root_device = image["RootDeviceName"]
    ebs_devices = [d for d in image["BlockDeviceMappings"] if "Ebs" in d]
    if len(ebs_devices) != 1 or ebs_devices[0]["DeviceName"] != root_device:
        raise RuntimeError("Unexpected additional EBS mappings; review storage cost before launch")
    volume_gb = max(30 if compute == "cpu" else 100, ebs_devices[0]["Ebs"]["VolumeSize"])
    if volume_gb > 200:
        raise RuntimeError("Image root disk exceeds this development job's storage limit")
    price = session.client("pricing", region_name="us-east-1")
    hourly = _hourly_or_monthly_rate(price, "AmazonEC2", {
        "instanceType": instance_type, "regionCode": region, "operatingSystem": "Linux",
        "tenancy": "Shared", "preInstalledSw": "NA", "capacitystatus": "Used"}, "Hrs")
    storage = _hourly_or_monthly_rate(price, "AmazonEC2", {
        "volumeApiName": "gp3", "regionCode": region, "productFamily": "Storage"}, "GB-Mo")
    vpcs = ec2.describe_vpcs(Filters=[{"Name": "is-default", "Values": ["true"]}])["Vpcs"]
    blockers = []
    # A presigned URL cannot outlive the STS/container session that signed it.
    # Botocore's refreshable providers expose this timestamp internally; never
    # export or log the frozen key/token. Unknown temporary expiry blocks launch.
    expiry, remaining, credential_error = _credential_lifetime(session, 300 if renewable_control else None)
    if credential_error:
        blockers.append(credential_error)
    subnet = group = None
    if len(vpcs) != 1:
        blockers.append("No unique default VPC; this driver does not change networking")
    else:
        vpc = vpcs[0]["VpcId"]
        subnets = ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": [vpc]}])["Subnets"]
        offered = {x["Location"] for page in ec2.get_paginator("describe_instance_type_offerings").paginate(
            LocationType="availability-zone", Filters=[{"Name": "instance-type", "Values": [instance_type]}])
            for x in page["InstanceTypeOfferings"]}
        candidates = sorted([s for s in subnets if s.get("MapPublicIpOnLaunch")
                             and s["AvailableIpAddressCount"] > 0 and s["AvailabilityZone"] in offered],
                            key=lambda s: s["SubnetId"])
        if candidates:
            subnet = candidates[0]["SubnetId"]
        else:
            blockers.append("No existing public default subnet offering " + instance_type)
        groups = ec2.describe_security_groups(Filters=[{"Name": "vpc-id", "Values": [vpc]},
                                                         {"Name": "group-name", "Values": ["default"]}])["SecurityGroups"]
        if len(groups) == 1 and not _has_external_ingress(groups[0]) and groups[0].get("IpPermissionsEgress"):
            group = groups[0]["GroupId"]
        else:
            blockers.append("Default security group has external ingress or lacks outbound access; not modified")
    if quota["Value"] - used < vcpus[instance_type]:
        blockers.append(f"Quota insufficient: {quota['Value']} total, {used} in use, {vcpus[instance_type]} needed")
    if active_ours:
        blockers.append("An active C/E6 instance already exists; inspect it instead of duplicating")
    expected = hourly * MAX_MINUTES / 60 + volume_gb * storage * STORAGE_RESERVE_HOURS / 730 + OTHER_COST_RESERVE_USD
    return session, {
        "checked_utc": datetime.now(timezone.utc).isoformat(), "region": region,
        "compute": compute, "instance_type": instance_type, "required_vcpus": vcpus[instance_type],
        "renewable_control": renewable_control,
        "quota": quota["Value"], "quota_code": quota["QuotaCode"], "quota_name": quota_name, "used_vcpus": used,
        "existing_relevant_instances": [{"id": i["InstanceId"], "type": i["InstanceType"],
                                    "state": i["State"]["Name"]} for i in gpu],
        "ami": ami, "image_name": image["Name"], "ami_owner": image["OwnerId"], "ssm_image_parameter": image_parameter,
        "root_device": root_device, "root_volume_gb": volume_gb,
        "subnet": subnet, "security_group": group, "external_inbound_rules": False if group else None,
        "hourly_compute_usd": hourly, "gp3_gb_month_usd": storage,
        "credential_expiry_utc": expiry.isoformat() if expiry else None,
        "credential_seconds_remaining_at_check": remaining,
        "shutdown_timer_minutes_from_bootstrap": MAX_MINUTES, "training_budget_seconds": TRAIN_SECONDS,
        "storage_reserve_hours": STORAGE_RESERVE_HOURS, "other_cost_allowance_usd": OTHER_COST_RESERVE_USD,
        "estimated_run_and_24h_storage_usd": expected, "blockers": blockers,
        "billing_limit": "Estimate and operational stop timers, not an AWS billing cap. If cloud-init never executes, the timer is not armed; caller must monitor EC2 and stop on failure/deadline. Retained EBS/S3 remain billable after stop.",
        "capacity_note": "Offering is not a capacity guarantee; no automatic larger-instance or regional fallback."}


def validate_bundle(path):
    """Inspect headers only; allow a plain source/data tree and no test arrays."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 1024 ** 3:
        raise ValueError("A local input tar.gz <= 1 GiB is required")
    names = []
    with tarfile.open(path, "r:gz") as tar:
        for member in tar:
            p = Path(member.name)
            if p.is_absolute() or ".." in p.parts or not (member.isfile() or member.isdir()):
                raise ValueError("Unsafe or non-regular bundle member")
            if member.isfile():
                names.append(member.name)
    roots = [prefix for prefix in ("", "repository/")
             if prefix + "src/srepair/eval/e6_development.py" in names and prefix + "data/bulk500.json" in names
             and prefix + "PAYLOAD_MANIFEST.json" in names]
    if len(roots) != 1:
        raise ValueError("Bundle must contain one source root and data/bulk500.json")
    root = roots[0]
    with tarfile.open(path, "r:gz") as tar:
        manifest = json.load(tar.extractfile(root + "data/bulk500.json"))
        allowed = {r["object_id"] for r in manifest["objects"] if r["split"] in ("train", "val") and r["seen"]}
        prefix = root + "data/objects/"
        object_ids = {name[len(prefix):].split("/")[0] for name in names if name.startswith(prefix)}
        if not object_ids or object_ids != allowed:
            raise ValueError("Bundle must contain all and only seen train/val object folders; no test arrays")
    return {"sha256": _sha(path), "bytes": path.stat().st_size, "source_root": root,
            "object_count": len(object_ids)}


def user_data(download, upload, status_url, bundle_sha256, source_root="", *, compute="cuda"):
    """Short-lived object-scoped URLs stay in EC2 user data, never printed."""
    template = r'''#!/bin/bash
set -u
umask 077
mkdir -p /opt/selection-repair-c/payload /opt/selection-repair-c/runtime
cd /opt/selection-repair-c
exec > >(tee -a runtime/runner.log) 2>&1
shutdown -P +150
DOWNLOAD_URL=__DOWNLOAD__
UPLOAD_URL=__UPLOAD__
STATUS_URL=__STATUS__
finish() {
  code=$?
  trap - EXIT
  if test -n "${PROGRESS_PID:-}"; then kill "$PROGRESS_PID" 2>/dev/null || true; fi
  cd /opt/selection-repair-c
  printf '{"phase":"finished","exit_code":%d,"utc":"%s"}\n' "$code" "$(date -u +%FT%TZ)" > runtime/status.json
  tar -czf runtime/results.tar.gz runtime/status.json runtime/runner.log runtime/hardware.json runtime/environment.txt payload/__ROOT__outputs 2>/dev/null || true
  if curl --fail --silent --show-error --retry 2 --max-time 180 -X PUT -H 'Content-Type: application/gzip' --data-binary @runtime/results.tar.gz "$UPLOAD_URL"; then
    printf '{"phase":"finished","exit_code":%d,"results_uploaded":true,"utc":"%s"}\n' "$code" "$(date -u +%FT%TZ)" > runtime/status.json
  else
    printf '{"phase":"finished","exit_code":%d,"results_uploaded":false,"utc":"%s"}\n' "$code" "$(date -u +%FT%TZ)" > runtime/status.json
  fi
  curl --fail --silent --show-error --retry 2 --max-time 30 -X PUT -H 'Content-Type: application/json' --data-binary @runtime/status.json "$STATUS_URL" || true
  shutdown -P now
}
trap finish EXIT
set -e
printf '{"phase":"bootstrapping"}\n' > runtime/status.json
curl --fail --silent --show-error --max-time 30 -X PUT -H 'Content-Type: application/json' --data-binary @runtime/status.json "$STATUS_URL"
__ENVIRONMENT_SETUP__
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PATH=/opt/selection-repair-c/venv/bin:$PATH
curl --fail --silent --show-error --retry 2 --max-time 600 "$DOWNLOAD_URL" -o runtime/input.tar.gz
echo '__SHA__  runtime/input.tar.gz' | sha256sum -c -
/opt/selection-repair-c/venv/bin/python - <<'PY'
import tarfile
from pathlib import Path
with tarfile.open('runtime/input.tar.gz') as t:
    if any(Path(m.name).is_absolute() or '..' in Path(m.name).parts or not (m.isfile() or m.isdir()) for m in t.getmembers()):
        raise RuntimeError('Unsafe bundle')
    t.extractall('payload', filter='data')
root=Path('payload/__ROOT__')
import json, hashlib
manifest=json.loads((root/'PAYLOAD_MANIFEST.json').read_text())['files']
actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name!='PAYLOAD_MANIFEST.json'}
if actual != set(manifest): raise RuntimeError('Payload manifest membership mismatch')
for name,expected in manifest.items():
    with (root/name).open('rb') as f: actual_hash=hashlib.file_digest(f,'sha256').hexdigest()
    if actual_hash != expected: raise RuntimeError('Payload file hash mismatch: '+name)
PY
# Model/data modules come only from the verified frozen input archive.
export PYTHONPATH=/opt/selection-repair-c/payload/__ROOT__src
/opt/selection-repair-c/venv/bin/python - <<'PY'
import json, platform, os, torch, numpy, scipy
compute='__COMPUTE__'
if torch.__version__.split('+')[0] != '2.5.1' or numpy.__version__ != '1.26.4' or scipy.__version__ != '1.14.1':
    raise RuntimeError('Pinned B runtime version mismatch')
if compute=='cuda':
    if torch.version.cuda != '12.4': raise RuntimeError('Expected pinned CUDA 12.4 wheel')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    torch.zeros(1,device='cuda'); torch.cuda.synchronize()
hardware={'platform':platform.platform(),'torch':torch.__version__,'cuda':torch.version.cuda,
          'numpy':numpy.__version__,'scipy':scipy.__version__, 'device':compute,
          'cpu_count':os.cpu_count(),'processor':platform.processor(),
          'gpu_name':torch.cuda.get_device_name(0) if compute=='cuda' else None}
json.dump(hardware,open('runtime/hardware.json','w'))
PY
/opt/selection-repair-c/venv/bin/python -m pip freeze > runtime/environment.txt
printf '{"phase":"training","device":"__COMPUTE__"}\n' > runtime/status.json
curl --fail --silent --show-error --max-time 30 -X PUT -H 'Content-Type: application/json' --data-binary @runtime/status.json "$STATUS_URL"
cd payload/__ROOT__
(
  while sleep 45; do
    if test -f outputs/c_e6_aws/status.json; then
      curl --fail --silent --show-error --max-time 30 -X PUT -H 'Content-Type: application/json' --data-binary @outputs/c_e6_aws/status.json "$STATUS_URL" || true
    fi
  done
) &
PROGRESS_PID=$!
timeout --signal=TERM --kill-after=30 7500 /opt/selection-repair-c/venv/bin/python -m srepair.eval.e6_development --objects data/objects --manifest data/bulk500.json --output outputs/c_e6_aws --b-handoff data/b_main_handoff --pca data/pca/full_train.npz --protocols click text --seeds 0 1 2 --backbones pointnet2 --steps 4000 --text-v2-confirmation __TEXT_CONFIRMATION__ --device __COMPUTE__ --benchmark-steps 100 --max-seconds 7200 --run
'''
    if compute not in ("cpu", "cuda"):
        raise ValueError("Explicit cpu or cuda compute required")
    # This bootstrap is for a newly created instance owned by this job. Keep
    # the DLAMI's preinstalled /opt/pytorch and NVIDIA driver unchanged.
    wheel = "cpu" if compute == "cpu" else "cu124"
    setup = f'''export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3-venv ca-certificates curl
python3 -c "import sys; assert sys.version_info[:2] == (3, 12), 'Expected Ubuntu 24.04 Python 3.12'"
python3 -m venv /opt/selection-repair-c/venv
{RUNTIME_PYTHON} -m pip install --disable-pip-version-check torch==2.5.1 --index-url https://download.pytorch.org/whl/{wheel}
{RUNTIME_PYTHON} -m pip install --disable-pip-version-check numpy==1.26.4 scipy==1.14.1
source /opt/selection-repair-c/venv/bin/activate'''
    return (template.replace("__DOWNLOAD__", shlex.quote(download)).replace("__UPLOAD__", shlex.quote(upload))
            .replace("__STATUS__", shlex.quote(status_url)).replace("__SHA__", bundle_sha256)
            .replace("__ROOT__", source_root).replace("__COMPUTE__", compute)
            .replace("__ENVIRONMENT_SETUP__", setup)
            .replace("__TEXT_CONFIRMATION__", shlex.quote(TEXT_V2_CONFIRMATION)))


def publish_control(session, s3, state, sequence, *, initial=False):
    """Publish only task-scoped capabilities, bounded by real STS expiry."""
    expiry, remaining, error = _credential_lifetime(session, 300 if initial else 100)
    if error:
        raise RuntimeError("Credential renewal cannot supply a safe lease")
    now = time.time()
    usable_until = min(state["deadline"], now + 600,
                       expiry.timestamp() - 60 if expiry else now + 600)
    ttl = int(usable_until - now)
    if ttl < 90:
        raise RuntimeError("No safe signing lifetime remains")
    operations = {"input_get": ("get_object", "input/bundle.tar.gz", {}),
                  "self_get": ("get_object", state["control_key"], {}),
                  "results_put": ("put_object", state["result_key"], {"ContentType": "application/gzip"}),
                  "status_put": ("put_object", state["progress_key"], {"ContentType": "application/json"}),
                  "terminal_put": ("put_object", state["status_key"], {"ContentType": "application/json"})}
    urls = {key: s3.generate_presigned_url(op, Params={"Bucket": state["bucket"], "Key": name, **extra},
                                         ExpiresIn=ttl) for key, (op, name, extra) in operations.items()}
    control = {"job_id": state["job_id"], "sequence": sequence, "issued_at": now,
               "usable_until": usable_until, "deadline": state["deadline"], "urls": urls}
    s3.put_object(Bucket=state["bucket"], Key=state["control_key"],
                  Body=json.dumps(control).encode(), ContentType="application/json")
    return control


def renewable_user_data(control, state, artifact):
    source = Path(__file__).with_name("aws_lease_agent.py").read_bytes()
    code = base64.b64encode(zlib.compress(source, 9)).decode()
    initial = {"job_id": state["job_id"], "bucket": state["bucket"], "region": state["plan"]["region"],
               "deadline": state["deadline"], "input_key": "input/bundle.tar.gz",
               "control_key": state["control_key"], "result_key": state["result_key"],
               "progress_key": state["progress_key"],
               "status_key": state["status_key"], "initial_url": control["urls"]["self_get"],
               "bundle_sha256": artifact["sha256"], "source_root": artifact["source_root"],
               "compute": "cpu", "text_confirmation": TEXT_V2_CONFIRMATION}
    if state.get("run_selection"):
        selection = validate_run_selection(state["run_selection"])
        initial["run_selection"] = {k: selection[k] for k in
            ("run_ids", "selection_sha256", "source_job_id", "source_plan_sha256")}
    blob = base64.b64encode(json.dumps(initial).encode()).decode()
    script = f'''#!/bin/bash
set -eu
umask 077
mkdir -p /opt/selection-repair-c/runtime
cd /opt/selection-repair-c
exec >>runtime/runner.log 2>&1
shutdown -P +150
python3 - <<'PY'
import base64,zlib
from pathlib import Path
Path('runtime/lease_agent.py').write_bytes(zlib.decompress(base64.b64decode('{code}')))
Path('runtime/initial.json').write_bytes(base64.b64decode('{blob}'))
PY
python3 runtime/lease_agent.py runtime/initial.json
'''
    if len(script.encode()) > 16 * 1024:
        raise ValueError("EC2 user data exceeds 16 KiB; do not launch")
    return script


class OwnershipError(RuntimeError):
    pass


def owned_instance(ec2, state):
    response = ec2.describe_instances(InstanceIds=[state["instance_id"]])
    instances = [i for r in response["Reservations"] for i in r["Instances"]]
    if len(instances) != 1 or instances[0]["InstanceId"] != state["instance_id"]:
        raise OwnershipError("Unexpected instance identity")
    instance = instances[0]
    tags = {t["Key"]: t["Value"] for t in instance.get("Tags", [])}
    if tags.get("Project") != PROJECT or tags.get("JobId") != state["job_id"]:
        raise OwnershipError("Instance ownership tags do not match this job")
    return instance


def control_job(session, state_path):
    """Must stay running in CloudShell; no detached-service availability promise."""
    state = json.loads(Path(state_path).read_text())
    if not state.get("renewable_control") or not state.get("instance_id"):
        raise ValueError("No renewable instance to control")
    from botocore.config import Config
    s3 = session.client("s3", endpoint_url=f"https://s3.{state['plan']['region']}.amazonaws.com",
                        config=Config(signature_version="s3v4"))
    ec2 = session.client("ec2")
    sequence = state["lease_sequence"]
    until = state["lease_usable_until"]
    while True:
        try:
            instance = owned_instance(ec2, state)
        except OwnershipError:
            state["controller_phase"] = "ownership_rejected"
            _write(state_path, state)
            raise
        except Exception as exc:
            state.update(controller_phase="ec2_status_retry", controller_error_type=type(exc).__name__)
            if time.time() < min(state["deadline"], until) - 5:
                try:
                    control = publish_control(session, s3, state, sequence + 1)
                    sequence, until = control["sequence"], control["usable_until"]
                    state.update(lease_sequence=sequence, lease_usable_until=until)
                except Exception:
                    pass
            _write(state_path, state)
            time.sleep(15)
            continue
        name = instance["State"]["Name"]
        if name in ("stopped", "terminated"):
            state.update(controller_phase="instance_" + name)
            _write(state_path, state)
            print(json.dumps({"controller": state["controller_phase"], "instance_id": state["instance_id"]}), flush=True)
            return state
        terminal = False
        try:
            job = json.loads(s3.get_object(Bucket=state["bucket"], Key=state["status_key"])["Body"].read())
            terminal = job.get("job_id") == state["job_id"] and job.get("phase") == "finished"
        except Exception:
            pass
        if terminal or time.time() >= min(state["deadline"], until) - 5:
            if name not in ("stopping", "shutting-down"):
                try:
                    ec2.stop_instances(InstanceIds=[state["instance_id"]])
                except Exception as exc:
                    state["stop_error_type"] = type(exc).__name__
            state["controller_phase"] = "waiting_for_stop"
        elif name not in ("stopping", "shutting-down"):
            try:
                control = publish_control(session, s3, state, sequence + 1)
                sequence, until = control["sequence"], control["usable_until"]
                state.update(lease_sequence=sequence, lease_usable_until=until, controller_phase="renewing")
            except Exception as exc:
                state.update(controller_phase="renewal_degraded", controller_error_type=type(exc).__name__)
        _write(state_path, state)
        # A separate key prevents controller heartbeats overwriting EC2 terminal status.
        public = {k: state.get(k) for k in ("job_id", "instance_id", "controller_phase", "deadline", "lease_sequence", "lease_usable_until")}
        try:
            s3.put_object(Bucket=state["bucket"], Key="output/controller_status.json",
                          Body=json.dumps(public).encode(), ContentType="application/json")
        except Exception:
            pass
        print(json.dumps(public), flush=True)
        time.sleep(20 if state["controller_phase"] == "waiting_for_stop" else 30)


def launch(session, plan, bundle, state_path, budget_usd):
    state_path = Path(state_path)
    if state_path.exists():
        raise FileExistsError("Existing job state; inspect --status instead of starting another instance")
    if plan["blockers"]:
        raise RuntimeError("Preflight blocks launch: " + "; ".join(plan["blockers"]))
    if budget_usd is None or budget_usd <= 0 or plan["estimated_run_and_24h_storage_usd"] > budget_usd:
        raise ValueError("Explicit budget is below the conservative run/storage estimate")
    artifact = validate_bundle(bundle)
    renewable = plan.get("renewable_control", False)
    if renewable and plan.get("compute") != "cpu":
        raise ValueError("Renewable launch requires explicit CPU")
    selection = plan.get("run_selection")
    if selection:
        if not renewable:
            raise ValueError("Run selection requires renewable CPU control")
        validate_run_selection(selection)
    _, _, credential_error = _credential_lifetime(session, 300 if renewable else None)
    if credential_error:
        raise RuntimeError(credential_error)
    from botocore.config import Config
    s3 = session.client("s3", endpoint_url=f"https://s3.{plan['region']}.amazonaws.com",
                        config=Config(signature_version="s3v4"))
    job_id = uuid.uuid4().hex
    bucket = BUCKET_PREFIX + job_id[:16]
    state = {"phase": "preparing", "project": PROJECT, "job_id": job_id, "plan": plan,
             "budget_usd": budget_usd, "bundle": artifact, "bucket": bucket,
             "result_key": "output/results.tar.gz", "status_key": "output/status.json",
             "instance_id": None, "resource_retention": "EBS and private S3 retained and billable; no automatic deletion"}
    state["renewable_control"] = renewable
    if selection:
        state["run_selection"] = selection
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.open("x") as f:
        json.dump(state, f, indent=2)
    try:
        kwargs = {"Bucket": bucket}
        if plan["region"] != "us-east-1":
            kwargs["CreateBucketConfiguration"] = {"LocationConstraint": plan["region"]}
        s3.create_bucket(**kwargs)
        s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
            "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
        s3.put_bucket_tagging(Bucket=bucket, Tagging={"TagSet": [{"Key": "Project", "Value": PROJECT}]})
        s3.upload_file(str(bundle), bucket, "input/bundle.tar.gz")
        # Upload may take time. Recheck immediately before URL signing, rather
        # than trusting the earlier preflight timestamp.
        _, _, credential_error = _credential_lifetime(session, 300 if renewable else None)
        if credential_error:
            raise RuntimeError(credential_error)
        if renewable:
            state.update(deadline=time.time() + MAX_MINUTES * 60, control_key="control/lease.json",
                         progress_key="output/progress.json")
            control = publish_control(session, s3, state, 0, initial=True)
            state.update(lease_sequence=0, lease_usable_until=control["usable_until"])
            bootstrap = renewable_user_data(control, state, artifact)
        else:
            urls = [s3.generate_presigned_url(operation, Params={"Bucket": bucket, "Key": key, **extra}, ExpiresIn=14400)
                for operation, key, extra in [
                    ("get_object", "input/bundle.tar.gz", {}),
                    ("put_object", state["result_key"], {"ContentType": "application/gzip"}),
                    ("put_object", state["status_key"], {"ContentType": "application/json"})]]
            bootstrap = user_data(*urls, artifact["sha256"], artifact["source_root"], compute=plan["compute"])
        state["phase"] = "launch_requested"
        _write(state_path, state)
        result = session.client("ec2").run_instances(
            ImageId=plan["ami"], InstanceType=plan["instance_type"], MinCount=1, MaxCount=1, ClientToken=job_id,
            NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": plan["subnet"], "Groups": [plan["security_group"]], "AssociatePublicIpAddress": True}],
            BlockDeviceMappings=[{"DeviceName": plan["root_device"], "Ebs": {"VolumeSize": plan["root_volume_gb"],
                "VolumeType": "gp3", "DeleteOnTermination": True, "Encrypted": True}}],
            InstanceInitiatedShutdownBehavior="stop", MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
            UserData=bootstrap,
            TagSpecifications=[{"ResourceType": "instance", "Tags": [{"Key": "Project", "Value": PROJECT},
                {"Key": "Name", "Value": INSTANCE_NAME}, {"Key": "JobId", "Value": job_id}]}])
        state.update(phase="launched", instance_id=result["Instances"][0]["InstanceId"],
                     launch_utc=datetime.now(timezone.utc).isoformat())
        _write(state_path, state)
        return state
    except Exception as exc:
        state.update(phase="launch_failed_or_ambiguous", error_type=type(exc).__name__,
                     recovery="Inspect state/bucket and EC2 JobId tag before any retry; do not delete this state or blindly relaunch")
        _write(state_path, state)
        raise


def status(state_path, session=None):
    state = json.loads(Path(state_path).read_text())
    session = session or _session(state["plan"]["region"])
    result = {"instance_id": state.get("instance_id"), "bucket": state["bucket"],
              "resource_retention": state["resource_retention"]}
    if state.get("instance_id"):
        instance = session.client("ec2").describe_instances(InstanceIds=[state["instance_id"]])["Reservations"][0]["Instances"][0]
        result["instance_state"] = instance["State"]["Name"]
    s3 = session.client("s3")
    try:
        result["job"] = json.loads(s3.get_object(Bucket=state["bucket"], Key=state["status_key"])["Body"].read())
    except s3.exceptions.NoSuchKey:
        if state.get("progress_key"):
            try:
                result["job"] = json.loads(s3.get_object(Bucket=state["bucket"], Key=state["progress_key"])["Body"].read())
            except s3.exceptions.NoSuchKey:
                result["job"] = {"phase": "no_status_uploaded"}
        else:
            result["job"] = {"phase": "no_status_uploaded"}
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--region", default="us-east-2")
    p.add_argument("--compute", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--renewable-control", action="store_true", help="CPU only: remain running to renew short-lived object URLs")
    p.add_argument("--run-selection", type=Path, help="Audited exact remaining-run JSON for a new continuation job")
    p.add_argument("--plan", type=Path, default=Path("c_e6_aws_plan.json"))
    p.add_argument("--state", type=Path, default=Path("c_e6_aws_state.json"))
    p.add_argument("--bundle", type=Path)
    p.add_argument("--budget-usd", type=float)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--launch", action="store_true")
    action.add_argument("--status", action="store_true")
    args = p.parse_args(argv)
    if args.status:
        print(json.dumps(status(args.state), indent=2))
        return
    selection = load_run_selection(args.run_selection) if args.run_selection else None
    if selection and (not args.renewable_control or args.compute != "cpu"):
        p.error("--run-selection requires --compute cpu --renewable-control")
    session, plan = inspect(args.region, compute=args.compute, renewable_control=args.renewable_control)
    if selection:
        plan["run_selection"] = selection
    _write(args.plan, plan)
    print(json.dumps(plan, indent=2))
    if args.launch:
        if args.bundle is None:
            p.error("--launch requires --bundle")
        result = launch(session, plan, args.bundle, args.state, args.budget_usd)
        print(json.dumps({"instance_id": result["instance_id"], "state": str(args.state),
                          "next": "Poll --status and verify stopped; retrieve the S3 result. Retained EBS/S3 remain billable."}))
        if args.renewable_control:
            control_job(session, args.state)


if __name__ == "__main__":
    main()
