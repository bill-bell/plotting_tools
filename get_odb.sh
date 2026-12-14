#!/usr/bin/sh
#SBATCH --job-name=get_odbs
#SBATCH --qos=nf
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=log/get_odb.%j.out
#SBATCH --error=log/get_odb.%j.out

#make logdir if not existing:
mkdir -p log
mkdir -p odbfiles

# Check required and optional arguments
# Positional arguments, in order:
#   $1  DATE_START   (required) first date, YYYYMMDD
#   $2  DATE_END     (required) last date, YYYYMMDD
#   $3  EXPVER       (required) experiment version
#   $4  CLASS        (default: e6)
#   $5  STREAM       (default: enda)
#   $6  TYPE         (default: mfb)
#   $7  REPTYPES     (default: all)
#   $8  NUMBER       (default: 0; "all" = 0/to/10)
#   $9  GET_MEMBERS  (default: false)
#   $10 FILTER       (default: false)
#   $11 CYCLE        (default: 00:00:00/12:00:00)
if [ $# -lt 3 ]; then
    echo "Usage: $0 <DATE_START> <DATE_END> <EXPVER> [CLASS] [STREAM] [TYPE] [REPTYPES] [NUMBER] [GET_MEMBERS] [FILTER] [CYCLE]"
    echo "Defaults: CLASS=e6 STREAM=enda TYPE=mfb REPTYPES=all NUMBER=0 GET_MEMBERS=false FILTER=false CYCLE=00:00:00/12:00:00"
    exit 1
fi

DATE_START="$1"
DATE_END="$2"
EXPVER="$3"
CLASS="${4:-e6}"
STREAM="${5:-enda}"
TYPE="${6:-mfb}"
REPTYPES="${7:-all}"
NUMBER="${8:-0}"
GET_MEMBERS="${9:-false}"
FILTER="${10:-false}"
CYCLE="${11:-00:00:00/12:00:00}"

if [ "$REPTYPES" = "all" ]; then
    SURFLAND="16001/16002/16003/16004/16025/16055/16056/16058/16065/16070/16071/16072/16073/16076/16077/16078/16090"
    SURFMAR="16005/16006/16007/16008/16009/16010/16011/16049/16050/16051/16052/16053/16054/16057/16061/16062/16063/16074/16083/16084/16091"
    UPPERAIRBALLOON="16013/16014/16019/16021/16022/16023/16024/16028/16045/16046/16047/16048/16068/16069/16075/16087"
    REPTYPE="${SURFLAND}/${SURFMAR}/${UPPERAIRBALLOON}"
elif [ "$REPTYPES" = "gnssro" ]; then
    REPTYPE="7002/7003/7004/7005/7006/7007/7008/7009"
# elif REPTYPE is a number, set it to that number
elif [[ "$REPTYPES" =~ ^[0-9]+$ ]]; then
    REPTYPE="${REPTYPES}"
else
    REPTYPE="16045/16046/16022/16019"
fi

if [ "$NUMBER" = "all" ]; then
    NUMBER="0/to/10"
else
    NUMBER="${NUMBER}"
fi

if [ ${DATE_START} -eq ${DATE_END} ]; then
    str_date="${DATE_START}"
else
    str_date="${DATE_START}/to/${DATE_END}"
fi


MARS_CMD='mars -g'
# STREAM='enda'
if [ "$CLASS" = "ea" ]; then
    MARS_CMD=mars
elif [ "$CLASS" = "rd" ]; then
    MARS_CMD=mars
    # STREAM='elda'
elif [ $EXPVER -eq 0001 ]; then
    MARS_CMD=mars
elif [ "$CLASS" = "e6" ] && [ $EXPVER -ge 5502 ]; then
    MARS_CMD=mars 
   #MARS_CMD='mars -n -t'
    # STREAM='lwda'
elif [ "$CLASS" = "e6" ] && [ $EXPVER -lt 5500 ]; then
    MARS_CMD='mars -g'
    # STREAM='lwda'
fi


echo "Using mars=${MARS_CMD}, class=${CLASS}, repotype=${REPTYPE} for expver=${EXPVER}"

if [ ${GET_MEMBERS} = true ]; then
    str_filter="filter='select andate, antime, reportype, varno@body, datum_status@body, eda_spread@errstat, obs_error@errstat, an_depar@body, fg_depar@body, obsvalue@body, vertco_reference_1@body, lat@hdr, lon@hdr, fg_depar@enda_1, fg_depar@enda_2, fg_depar@enda_3, fg_depar@enda_4, fg_depar@enda_5, fg_depar@enda_6, fg_depar@enda_7, fg_depar@enda_8, fg_depar@enda_9, fg_depar@enda_10, obsvalue@enda_1, obsvalue@enda_2, obsvalue@enda_3, obsvalue@enda_4, obsvalue@enda_5, obsvalue@enda_6, obsvalue@enda_7, obsvalue@enda_8, obsvalue@enda_9, obsvalue@enda_10 where datum_status@body==1',"
# check if filter is an integer. If so, filter according to varno@body; e.g. when filter=2, filter according to '... where varno@body==2'
elif [[ "$FILTER" =~ ^[0-9]+$ ]]; then
    str_filter="filter='select andate, antime, reportype, varno@body, datum_status@body, eda_spread@errstat, obs_error@errstat, an_depar@body, fg_depar@body, obsvalue@body, vertco_reference_1@body, vertco_type@body, lat@hdr, lon@hdr where varno@body==${FILTER}',"
elif [ ${FILTER} = "surf" ]; then
    str_filter="filter='select andate, antime, reportype, varno@body, datum_status@body, eda_spread@errstat, obs_error@errstat, an_depar@body, fg_depar@body, obsvalue@body, vertco_reference_1@body, lat@hdr, lon@hdr where vertco_reference_1@body>900 and vertco_type@body==1',"
elif [ ${FILTER} = true ]; then
    str_filter="filter='select andate, antime, date@hdr, time@hdr, reportype, varno@body, datum_status@body, eda_spread@errstat, obs_error@errstat, an_depar@body, fg_depar@body, obsvalue@body, vertco_reference_1@body, vertco_type@body, lat@hdr, lon@hdr where datum_status@body==1',"
else
    str_filter=""
fi

# odb_filter="'select andate, antime, reportype, varno@body, datum_status@body, eda_spread@errstat, obs_error@errstat, an_depar@body, fg_depar@body, obsvalue@body, vertco_reference_1@body, lat@hdr, lon@hdr, fg_depar@enda_1, fg_depar@enda_2, fg_depar@enda_3, fg_depar@enda_4, fg_depar@enda_5, fg_depar@enda_6, fg_depar@enda_7, fg_depar@enda_8, fg_depar@enda_9, fg_depar@enda_10, obsvalue@enda_1, obsvalue@enda_2, obsvalue@enda_3, obsvalue@enda_4, obsvalue@enda_5, obsvalue@enda_6, obsvalue@enda_7, obsvalue@enda_8, obsvalue@enda_9, obsvalue@enda_10 where datum_status@body==1'"

# Read the retrieve block
RETRIEVE_BLOCK="
retrieve,
class=${CLASS},
date=${DATE_START}/to/${DATE_END},
expver=${EXPVER},
reportype=${REPTYPE},
stream=${STREAM},
number=${NUMBER},
time=${CYCLE},
type=${TYPE},
${str_filter}
target=\"odbfiles/${EXPVER}_${CLASS}_${STREAM}_${DATE_START}-${DATE_END}_${REPTYPES}_${FILTER}.${TYPE}\"
"

# Create the MARS job script
echo "Creating jobmars script..."

tmpfile=$(mktemp jobmars.XXXXXX)
echo "$tmpfile"

cat <<EOMARS2 >$tmpfile
$RETRIEVE_BLOCK
EOMARS2

# Execute the MARS request
${MARS_CMD} <$tmpfile
rm $tmpfile

