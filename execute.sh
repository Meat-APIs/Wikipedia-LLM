#!/usr/bin/env bash
set -eu

STEPS=${1:-5008}
NP=${2:-2}
ROOT=$(cd "$(dirname "$0")" && pwd)
DATASET=${3:-"$ROOT/Training/Parsed/Partial"}
CHECKPOINT_DIR="$ROOT/checkpoints"
ARCH=${ARCH:-sm_50}
MPI_HOSTS=${MPI_HOSTS:-localhost,node2}
MPI_TCP_NETWORK=${MPI_TCP_NETWORK:-192.168.50.0/24}
MPI_NETWORK_ARGS=(--mca pml ob1 --mca btl self,sm,tcp --mca btl_tcp_if_include "$MPI_TCP_NETWORK" --mca btl_tcp_port_min_v4 1025)

if [ "$STEPS" -le 0 ] || [ "$NP" -le 0 ]; then
	echo "STEPS and NP must be positive"
	exit 1
fi

if [ "$((STEPS % 16))" -ne 0 ] || [ "$((16 % NP))" -ne 0 ] ||
	[ "$((STEPS % NP))" -ne 0 ]; then
	echo "STEPS must be divisible by 16 and NP; NP must divide 16"
	exit 1
fi

mkdir -p "$CHECKPOINT_DIR"

# make -C "$ROOT/Project1"
make -C "$ROOT/Project2" clean
make -C "$ROOT/Project2" ARCH="$ARCH"
make -C "$ROOT/Project3"
make -C "$ROOT/Project4" clean
make -C "$ROOT/Project4" ARCH="$ARCH"

 echo "Serial"
(cd "$ROOT/Project1" && ./project1 "$STEPS" "$DATASET" "$CHECKPOINT_DIR/project1.checkpoint" --noninteractive)
echo "CUDA"
(cd "$ROOT/Project2" && ./project2 "$STEPS" "$DATASET" "$CHECKPOINT_DIR/project2.checkpoint" --noninteractive)
echo "MPI"
(cd "$ROOT/Project3" && mpirun "${MPI_NETWORK_ARGS[@]}" --host "$MPI_HOSTS" --map-by node --oversubscribe -np "$NP" ./project3 "$STEPS" "$DATASET" "$CHECKPOINT_DIR/project3.checkpoint" --noninteractive)
echo "MPI+CUDA"
(
	cd "$ROOT/Project4"
	export LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64:$HOME/.local/cuda-12.9/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
	mpirun "${MPI_NETWORK_ARGS[@]}" --host "$MPI_HOSTS" --map-by node --oversubscribe -x LD_LIBRARY_PATH -np "$NP" ./project4 "$STEPS" "$DATASET" "$CHECKPOINT_DIR/project4.checkpoint" --share-gpu --noninteractive
)