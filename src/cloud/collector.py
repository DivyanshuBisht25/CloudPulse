import csv
import io
import os
from datetime import UTC, datetime, timedelta

import boto3

LOOKBACK_HOURS = 12


def to_rows(points):
    return sorted(
        (p["Timestamp"].strftime("%Y-%m-%d %H:%M:%S"), round(p["Average"], 4))
        for p in points
    )


def to_csv(rows):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["timestamp", "value"])
    w.writerows(rows)
    return buf.getvalue()


def handler(event, context, cw=None, s3=None):
    cw = cw or boto3.client("cloudwatch")
    s3 = s3 or boto3.client("s3")
    end = datetime.now(UTC)
    resp = cw.get_metric_statistics(
        Namespace="AWS/EC2",
        MetricName="CPUUtilization",
        Dimensions=[{"Name": "InstanceId", "Value": os.environ["INSTANCE_ID"]}],
        StartTime=end - timedelta(hours=LOOKBACK_HOURS),
        EndTime=end,
        Period=300,
        Statistics=["Average"],
    )
    rows = to_rows(resp["Datapoints"])
    if not rows:  # never overwrite a good file with an empty one
        return {"points": 0, "written": False}
    s3.put_object(
        Bucket=os.environ["BUCKET"],
        Key="aws_run.csv",
        Body=to_csv(rows).encode("utf-8"),
        ContentType="text/csv",
    )
    return {"points": len(rows), "written": True}
