#!/usr/bin/sh
#SBATCH --job-name=get_grib
#SBATCH --qos=nf
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=log/get_grib.%j.out
#SBATCH --error=log/get_grib.%j.out

# Make logdir and output dir if not existing
mkdir -p log
mkdir -p gribfiles

# Check required arguments
if [ $# -lt 3 ]; then
    echo "Usage: $0 <DATE_START> <DATE_END> <EXPVER> [PARAM] [STREAM] [CLASS] [LEVTYPE] [LEVELIST] [NUMBER] [TIME] [TYPE] [GRID]"
    echo "Defaults: PARAM=130 STREAM=enda CLASS=e6 LEVTYPE=ml LEVELIST=1/to/137 NUMBER=0 TIME=00:00:00 TYPE=an GRID=24"
    exit 1
fi

DATE_START="$1"
DATE_END="$2"
EXPVER="$3"
PARAM="${4:-130}"
STREAM="${5:-enda}"
CLASS="${6:-e6}"
LEVTYPE="${7:-ml}"
LEVELIST="${8:-1/to/137}"
NUMBER="${9:-0}"
TIME="${10:-00:00:00}"
TYPE="${11:-an}"
GRID="${12:-24}"
AREA="${13:-}"
# if stream is oper or lwda, set number to 1 (?????)
# if [ "$STREAM" = "oper" ] || [ "$STREAM" = "lwda" ]; then
#     NUMBER="1"
# fi

STR_ITER=""
# if type is 4i, get iterations 0/1/2
if [ "$TYPE" = "4i" ]; then
    STR_ITER="iteration=0/1/2,"
fi

# Determine which mars command to use
MARS_CMD='mars -g'
if [ "$CLASS" = "ea" ]; then
    MARS_CMD=mars
elif [ "$CLASS" = "rd" ]; then
    MARS_CMD=mars
elif [ "$EXPVER" = "0001" ]; then
    MARS_CMD=mars
elif [ "$CLASS" = "e6" ] && [ "$EXPVER" -ge 5502 ] 2>/dev/null; then
    MARS_CMD=mars
elif [ "$CLASS" = "e6" ] && [ "$EXPVER" -lt 5500 ] 2>/dev/null; then
    MARS_CMD='mars -g'
fi

# Build date string
if [ "${DATE_START}" = "${DATE_END}" ]; then
    str_date="${DATE_START}"
else
    str_date="${DATE_START}/to/${DATE_END}"
fi

# if CLASS=e6, add paramtype=base to the retrieve block. otherwise leave empty ('')
if [ "$CLASS" = "e6" ]; then
    str_paramtype="paramtype=base,"
    str_timespan="timespan=none,"
else
    str_paramtype=""
    str_timespan=""
fi

# if LEVTYPE=sfc, set str_levelist to empty, otherwise set it to levelist=${LEVELIST}
if [ "$LEVTYPE" = "sfc" ]; then
    str_levelist=""
else
    str_levelist="levelist=${LEVELIST},"
fi

# if AREA is not empty, add area=${AREA} to the retrieve block. otherwise leave empty ('')
if [ -n "$AREA" ]; then
    str_area="area=${AREA},"
    # add area information to the filename, replacing / with _ and removing spaces
    str_filename_area=$(echo "${AREA}" | sed 's/\//_/g' | sed 's/ //g')
    # add leading underscore:
    str_filename_area="_${str_filename_area}"
else
    str_area=""
    str_filename_area=""
fi

TARGET="gribfiles/${TYPE}_${PARAM}_${EXPVER}_${CLASS}_${STREAM}_${DATE_START}-${DATE_END}${str_filename_area}.grib"

echo "Using mars=${MARS_CMD}, class=${CLASS}, stream=${STREAM}, expver=${EXPVER}, param=${PARAM}"
echo "Target: ${TARGET}"

# Build the retrieve block
RETRIEVE_BLOCK="
retrieve,
class=${CLASS},
date=${str_date},
expver=${EXPVER},
${str_levelist}
levtype=${LEVTYPE},
number=${NUMBER},
param=${PARAM},
${str_paramtype}
stream=${STREAM},
time=${TIME},
${str_timespan}
grid=${GRID},
${STR_ITER}
${str_area}
type=${TYPE},
target=\"${TARGET}\"
"

# Create temporary MARS job script
tmpfile=$(mktemp jobmars.XXXXXX)
echo "$tmpfile"

cat <<EOMARS >$tmpfile
$RETRIEVE_BLOCK
EOMARS

# Execute the MARS request
${MARS_CMD} <$tmpfile
rm $tmpfile
