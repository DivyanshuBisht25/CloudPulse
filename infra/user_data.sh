#!/bin/bash
# Safety timer: shut down after 270 minutes. Terraform makes shutdown = terminate.
shutdown -h +270

# Run $1 busy loops for $2 seconds.
burn() {
  for i in $(seq "$1"); do
    timeout "$2" sh -c 'while :; do :; done' &
  done
  wait
}

while true; do
  sleep $((420 + RANDOM % 480))                    # rest 7-15 minutes
  burn $((1 + RANDOM % 2)) $((30 + RANDOM % 120))  # 1 or 2 busy CPUs for 30-150 s
done
