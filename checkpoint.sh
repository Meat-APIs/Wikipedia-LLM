#!/usr/bin/env bash
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 4 ]; then
	echo "Usage: $0 <project-number> [steps] [processes] [dataset-directory]" >&2
	exit 1
fi

PROJECT=$1
<<<<<<< HEAD
STEPS=${2:-128}
=======
STEPS=${2:-5008}
>>>>>>> d34f23d4e594caf2cb482e1cc64e4f01448a0690
NP=${3:-1}
ROOT=$(cd "$(dirname "$0")" && pwd)
DATASET=${4:-"$ROOT/Training/Parsed/Partial"}
MPI_HOSTS=${MPI_HOSTS:-localhost,node2}
MPI_TCP_NETWORK=${MPI_TCP_NETWORK:-192.168.50.0/24}

case "$PROJECT" in
	1|2|3|4) ;;
	*) echo "Project number must be 1, 2, 3, or 4" >&2; exit 1 ;;
esac

if [[ ! "$STEPS" =~ ^[1-9][0-9]*$ || ! "$NP" =~ ^[1-9][0-9]*$ ]]; then
	echo "Steps and processes must be positive integers" >&2
	exit 1
fi

if (( STEPS % 16 != 0 || 16 % NP != 0 )); then
	echo "Steps must be divisible by 16 and processes must divide 16" >&2
	exit 1
fi

CHECKPOINT="$ROOT/checkpoints/project${PROJECT}.checkpoint"
EXECUTABLE="$ROOT/Project${PROJECT}/project${PROJECT}"
if [ ! -r "$CHECKPOINT" ]; then
	echo "Cannot read checkpoint: $CHECKPOINT" >&2
	exit 1
fi
if [ ! -x "$EXECUTABLE" ]; then
	echo "Executable not found: $EXECUTABLE" >&2
	exit 1
fi

echo "Answer y to load the checkpoint, then n to generate text or y to continue training."
cd "$ROOT/Project${PROJECT}"
if [ "$PROJECT" = 2 ] || [ "$PROJECT" = 4 ]; then
	export LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64:$HOME/.local/cuda-12.9/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [ "$PROJECT" = 3 ] || [ "$PROJECT" = 4 ]; then
	MPI_ARGS=(--mca pml ob1 --mca btl self,sm,tcp --mca btl_tcp_if_include "$MPI_TCP_NETWORK" --mca btl_tcp_port_min_v4 1025)
	MPI_ARGS+=(--host "$MPI_HOSTS" --map-by node --oversubscribe -np "$NP")
	if [ "$PROJECT" = 4 ]; then
		MPI_ARGS+=(-x LD_LIBRARY_PATH)
		exec mpirun "${MPI_ARGS[@]}" "$EXECUTABLE" "$STEPS" "$DATASET" "$CHECKPOINT" --share-gpu
	fi
	exec mpirun "${MPI_ARGS[@]}" "$EXECUTABLE" "$STEPS" "$DATASET" "$CHECKPOINT"
fi

exec "$EXECUTABLE" "$STEPS" "$DATASET" "$CHECKPOINT"
