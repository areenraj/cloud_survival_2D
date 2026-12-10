#!/bin/bash -l
#SBATCH --job-name=hvc_analysis
#SBATCH --account=lp_edu_amrvac
#SBATCH --clusters=wice
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=hvc_analysis.%j.out

# Diagnostics and paper-style movie for ONE run (2D or 3D). Edit the block below, then
#   sbatch hvc_analysis.slurm
# Memory: about 1 GB per process for a 4 GB 3D snapshot, so ~8 GB with 8 processes.
# Time: a 3D snapshot takes ~10 s per process for each script; 2D snapshots well under 1 s.
# Both scripts keep their per-snapshot results (diagnostics/cache, <movie>_frames), so a
# rerun after the simulation has written more snapshots only processes the new ones.

# ---- edit these ---------------------------------------------------------------------------
ANALYSIS_DIR=$VSC_DATA/hvc_analysis          # folder with hvc_dat.py, hvc_movie.py, hvc_diagnostics.py
VENV=$VSC_DATA/venv_hvc                       # ABSOLUTE path of the venv with numpy and matplotlib (+ imageio-ffmpeg)
PY_MODULE=""                                  # Python module the venv was made with ("" = none)
FFMPEG_MODULE=""                              # only if built with the same GCCcore as PY_MODULE, otherwise Lmod
                                              # swaps Python's libraries; "" + imageio-ffmpeg in the venv is simpler
RUN_DIR=$VSC_SCRATCH/hvc3d_adiabatic/output   # folder with the run's .dat files
BASE=hvc3d_adiabatic                          # base_filename: snapshots are ${BASE}0000.dat, ${BASE}0001.dat, ...
REF=""                                        # t = 0 snapshot if it is not among them ("" = automatic)
LABEL="AGILE 3D adiabatic"                    # used in graph titles and in the movie corner
OUT_DIR=$VSC_SCRATCH/hvc_analysis/$BASE
DO_DIAG=1
DO_MOVIE=1
COMMON_OPTS=""                                # options valid for both, e.g. "--bulk-zmin 540"
DIAG_OPTS=""                                  # e.g. "--smooth 3 --cd-model 2.6"
MOVIE_OPTS=""                                 # e.g. "--fps 10"
# -------------------------------------------------------------------------------------------

module purge
[ -n "$PY_MODULE" ] && module load $PY_MODULE
[ -n "$FFMPEG_MODULE" ] && module load $FFMPEG_MODULE
source $VENV/bin/activate || exit 1
export MPLCONFIGDIR=$VSC_SCRATCH/.mplconfig   # matplotlib cache outside the small home quota
export OMP_NUM_THREADS=1                       # parallelism is over snapshots, one thread each

FILES="$RUN_DIR/${BASE}[0-9][0-9][0-9][0-9].dat"
NJ=${SLURM_CPUS_PER_TASK:-1}
REF_OPT=""
[ -n "$REF" ] && REF_OPT="--ref $REF"
mkdir -p $OUT_DIR

echo "snapshots : $(ls $FILES 2>/dev/null | wc -l) matching $FILES"
echo "output    : $OUT_DIR"
echo "VIRTUAL_ENV: ${VIRTUAL_ENV:-none}"
python -c "import sys; print('python', sys.version.split()[0], sys.executable)"
python -c "import numpy, matplotlib; print('numpy', numpy.__version__, '| matplotlib', matplotlib.__version__)" \
    || { echo "numpy/matplotlib are not installed for the python above: activate $VENV and run  python -m pip install numpy matplotlib"; exit 1; }
command -v ffmpeg >/dev/null || python -c "import imageio_ffmpeg" 2>/dev/null \
    || echo "ffmpeg not found: the movie step keeps the frames and prints the ffmpeg command"

if [ "$DO_DIAG" = 1 ]; then
    python $ANALYSIS_DIR/hvc_diagnostics.py "$FILES" -o $OUT_DIR/diagnostics --label "$LABEL" -j $NJ \
        $REF_OPT $COMMON_OPTS $DIAG_OPTS || exit 1
fi
if [ "$DO_MOVIE" = 1 ]; then
    python $ANALYSIS_DIR/hvc_movie.py "$FILES" -o $OUT_DIR/$BASE.mp4 --label "$LABEL" -j $NJ \
        $REF_OPT $COMMON_OPTS $MOVIE_OPTS || exit 1
fi
ls -l $OUT_DIR
