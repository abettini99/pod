#!/bin/bash
## Timer solution used in https://unix.stackexchange.com/questions/53841/how-to-use-a-timer-in-bash
SECONDS=0

python direct.py retau180 ./export/ --tmax 701

### Default
#if [ "$1" == "" ]; then
# echo "Executes decomposition file on test case of choice, where the testcase is given"
# echo "by the name of the folder where the processed data lives in.                   "
# echo "   dpod - proper orthogonal decomposition (spatial+temporal-weighted direct)   "
# echo "" 
# echo "syntax:                                                                        "
# echo "        r {foldername} {dataratio=-1} {keigs=300} {nfiles=-1} {coeffs=1}       "
# echo ""
# echo "input:                                                                         "
# echo "        {foldername} - name of folder in ./procdata/ to process.               "
# echo "        {dataratio} - the dataratio that is used for for calculating the modes."
# echo "                      by default, this ratio is equal to -1 ( == 1).           "
# exit
#fi
#
### Execute POD decomposition (either snapshot or direct)
### Check bash file inputs
#if [ "$1" == "" ]; then
#   echo "Missing foldername"
#   exit
#else
#   #### ================= ####
#   #### Prepare directory ####
#   #### ================= ####
#   # Set default variables
#   PROCFOLDER="${1}"
#   DATARATIO=${2:--1}
#   KEIGS=${3:-300}
#   NFILES=${4:--1}
#   COEFFS=${5:-1}
#   if [ ${NFILES} == -1 ]; then
#      EXPORTFOLDER="${PROCFOLDER}"
#   else
#      EXPORTFOLDER="${PROCFOLDER}_n${NFILES}"
#   fi
#   if [ ${DATARATIO} == -1 ]; then
#      EXPORTFOLDER="${EXPORTFOLDER}"
#   else
#      EXPORTFOLDER="${EXPORTFOLDER}_r${DATARATIO}"
#   fi
#
#   echo "Processing folder              ... ${PROCFOLDER}"   
#   echo "Using dataratio                ... ${DATARATIO}"
#   echo "Finding first                  ... ${KEIGS} modes (excluding mean)"
#   echo "Using nfiles                   ... ${NFILES}"
#   echo "Coefficient flag               ... ${COEFFS}"
#
#   # Remove old logs, modes.tar
#   # -f flag to suppress missing files.
#   rm -f log
#   rm -f modes.tar
#
#   # Remove old content from directory if it exists, otherwise create directories
#   if [ -d ./exports/$EXPORTFOLDER ]; then
#      # from executable
#      rm -f exports/$EXPORTFOLDER/arrays/*arr.npz
#      rm -f exports/$EXPORTFOLDER/modes/*.xyz
#      rm -f exports/$EXPORTFOLDER/modes/*.q
#      rm -f exports/$EXPORTFOLDER/modes/*.dat
#      rm -f exports/$EXPORTFOLDER/mp4s/*.mp4s
#      rm -f exports/$EXPORTFOLDER/mp4s/slices/*.png
#      rm -f exports/$EXPORTFOLDER/pdfs/*.pdfs
#      rm -f exports/$EXPORTFOLDER/pngs/*.png
#
#      # from dependents
#      rm -f exports/$EXPORTFOLDER/arrays/*.decomposition # from bulk_tcf.py
#      rm -f exports/$EXPORTFOLDER/arrays/meshdata.npz    # from this file
#   else
#      mkdir exports/$EXPORTFOLDER
#      mkdir exports/$EXPORTFOLDER/arrays
#      mkdir exports/$EXPORTFOLDER/modes
#      mkdir exports/$EXPORTFOLDER/mp4s
#      mkdir exports/$EXPORTFOLDER/mp4s/slices
#      mkdir exports/$EXPORTFOLDER/pdfs
#      mkdir exports/$EXPORTFOLDER/pngs
#   fi
#
#   ## Copy meshdata to exports 
#   cp ./procdata/$PROCFOLDER/meshdata.npz ./exports/$EXPORTFOLDER/arrays/meshdata.npz
#   
#   #### =========== ####
#   #### Execute POD ####
#   #### =========== ####
#   ## Direct POD 
#   echo -e "\nExecuting decomposition for u"
#   python src/decomp/dpod.py u ./procdata/$PROCFOLDER ./exports/$EXPORTFOLDER --dataratio=${DATARATIO} --keigs=${KEIGS} --nfiles=${NFILES} --coeffs=${COEFFS}
#   echo -e "\nExecuting decomposition for v"
#   python src/decomp/dpod.py v ./procdata/$PROCFOLDER ./exports/$EXPORTFOLDER --dataratio=${DATARATIO} --keigs=${KEIGS} --nfiles=${NFILES} --coeffs=${COEFFS}
#   echo -e "\nExecuting decomposition for w"
#   python src/decomp/dpod.py w ./procdata/$PROCFOLDER ./exports/$EXPORTFOLDER --dataratio=${DATARATIO} --keigs=${KEIGS} --nfiles=${NFILES} --coeffs=${COEFFS}
#   # echo -e "\nExecuting decomposition for p"
#   # python src/decomp/dpod.py p ./procdata/$PROCFOLDER ./exports/$EXPORTFOLDER --dataratio=${DATARATIO} --keigs=${KEIGS} --nfiles=${NFILES} --coeffs=${COEFFS}
#
#   #### =============== ####
#   #### Prepare results ####
#   #### =============== ####
#   echo -ne "\nTarballing results             ... "
#   tar cf modes.tar -C exports/$EXPORTFOLDER/modes/ .
#   echo "done"
#fi # End of dpod
#
##### ================= ####
##### Timer Information ####
##### ================= ####
#echo "" # extra whiteline
#if (( $SECONDS > 3600 )); then
#    let "hours=SECONDS/3600"
#    let "minutes=(SECONDS%3600)/60"
#    let "seconds=(SECONDS%3600)%60"
#    echo "Decomposition completed in $hours hour(s), $minutes minute(s) and $seconds second(s)" 
#elif (( $SECONDS > 60 )); then
#    let "minutes=(SECONDS%3600)/60"
#    let "seconds=(SECONDS%3600)%60"
#    echo "Decomposition completed in $minutes minute(s) and $seconds second(s)"
#else
#    echo "Decomposition completed in $SECONDS seconds"
#fi
