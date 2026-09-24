#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 JOB_ID" >&2
    echo "Pauses the batch launcher's srun process, preserving a running allocation." >&2
    exit 2
}

[[ $# -eq 1 && $1 =~ ^[0-9]+$ ]] || usage
job_id=$1
state=$(squeue -h -j "$job_id" -o '%T' 2>/dev/null || true)
[[ -n $state ]] || { echo "Job $job_id is not pending or running." >&2; exit 1; }
if [[ $state == PENDING ]]; then
    echo "Job $job_id is pending and has no allocation or launcher to pause." >&2
    echo "Use: scontrol hold $job_id" >&2
    exit 1
fi
[[ $state == RUNNING ]] || { echo "Job $job_id is in state $state; only RUNNING jobs can be paused." >&2; exit 1; }

batch_host=$(scontrol show job "$job_id" | sed -n 's/.*BatchHost=\([^ ]*\).*/\1/p')
[[ -n $batch_host ]] || { echo "Could not determine BatchHost for $job_id." >&2; exit 1; }

mapfile -t matches < <(
    srun --jobid="$job_id" --overlap --nodes=1 --ntasks=1 \
        --nodelist="$batch_host" --gres=none --quiet \
        bash -c '
            # Other jobs of ours can share this node; keep only this job'\''s sruns.
            for p in $(pgrep -u "$USER" -x srun); do
                tr "\0" "\n" < "/proc/$p/environ" 2>/dev/null | grep -qx "SLURM_JOB_ID=$1" &&
                    ps -o pid=,ppid=,args= -p "$p"
            done; true' _ "$job_id" |
    awk '
        /[s]run .*--container-image=/ { pid[NR] = $1; ppid[NR] = $2; is_srun[$1] = 1
            line = $0; sub(/^ *[0-9]+ +[0-9]+ /, "", line); args[NR] = line }
        # srun forks a helper copy of itself; keep only the parent launcher.
        END { for (i in pid) if (!(ppid[i] in is_srun)) print pid[i], args[i] }
    '
)
if [[ ${#matches[@]} -ne 1 ]]; then
    echo "Expected one batch container launcher for $job_id; found ${#matches[@]}." >&2
    printf '%s\n' "${matches[@]}" >&2
    echo "Inspect with: scontrol show step $job_id" >&2
    exit 1
fi

pid=${matches[0]%% *}
echo "Pausing launcher PID $pid on $batch_host (job $job_id)."
srun --jobid="$job_id" --overlap --nodes=1 --ntasks=1 \
    --nodelist="$batch_host" --gres=none --quiet kill -STOP "$pid"
state_after=$(srun --jobid="$job_id" --overlap --nodes=1 --ntasks=1 \
    --nodelist="$batch_host" --gres=none --quiet ps -p "$pid" -o stat= | tr -d '[:space:]')
[[ $state_after == T* || $state_after == *T* ]] || {
    echo "Launcher PID $pid did not report a stopped state: $state_after" >&2
    exit 1
}
echo "Paused: PID $pid state=$state_after. The allocation remains held."
