#!/bin/bash
## Timer solution used in https://unix.stackexchange.com/questions/53841/how-to-use-a-timer-in-bash
SECONDS=0

## Default
if [ "$1" == "" ]; then
 echo "produce plots from decomposition files"
 echo "" 
 echo "syntax: pp plots  {foldername} {#modes}"
 echo "syntax: pp stats  {foldername} {#modes}"
 echo "syntax: pp dsensi {foldername} {fps=15}"
 echo "syntax: pp anims  {foldername} {#modes} {nfiles=2700} {fps=30}"
 echo "syntax: pp amm    {foldername} {#modes} {fps=30}"
 exit
fi

## Post processing
if [ "${1}" == "plots" ]; then
    python src/post/plots.py ./procdata/$2 ./exports/$2 $3
elif [ "${1}" == "stats" ]; then
    python src/post/stats.py ./exports/$2 $3
elif [ "${1}" == "dsensi" ]; then
    FPS=${3:-15}

    # # Calculate Jaccard index
    # python src/post/postSensitivity.py ./exports/${2}_dss ./exports/${2}_dss/postprocess/

    # Create plots
    #rm ./exports/${2}_dss/postprocess/slices/*.png
#    python src/post/sensitivityJaccardPlots.py ./exports/${2}_dss/postprocess/ ./exports/${2}_dss/postprocess/
    python src/post/sensitivityModePlots.py ./exports/${2}_dss/ ./exports/${2}_dss/postprocess/ ./exports/${2}_dss/postprocess/ --mode 1 --filePrefix d e f
    python src/post/sensitivityModePlots.py ./exports/${2}_dss/ ./exports/${2}_dss/postprocess/ ./exports/${2}_dss/postprocess/ --mode 2 --filePrefix g h i
#     python src/post_pdfs/sensitivityModePlots.py ./exports/${2}_dss/ ./exports/${2}_dss/postprocess/ ./exports/${2}_dss/postprocess/ --mode 2 --filePrefix d e f
#
#    # Make videos of data requirement
#    python src/utils/moviemaker.py ./exports/${2}_dss/postprocess/slices/ ./exports/${2}_dss/postprocess/uJaccard.mp4 --filePrefix a --fps ${FPS}
#    python src/utils/moviemaker.py ./exports/${2}_dss/postprocess/slices/ ./exports/${2}_dss/postprocess/vJaccard.mp4 --filePrefix b --fps ${FPS} 
#    python src/utils/moviemaker.py ./exports/${2}_dss/postprocess/slices/ ./exports/${2}_dss/postprocess/wJaccard.mp4 --filePrefix c --fps ${FPS}
#
    # Make videos of first fluctuation mode 
    python src/utils/moviemaker.py ./exports/${2}_dss/postprocess/slices/ ./exports/${2}_dss/postprocess/uMode1.mp4 --filePrefix d --fps ${FPS} 
    python src/utils/moviemaker.py ./exports/${2}_dss/postprocess/slices/ ./exports/${2}_dss/postprocess/vMode1.mp4 --filePrefix e --fps ${FPS}
    python src/utils/moviemaker.py ./exports/${2}_dss/postprocess/slices/ ./exports/${2}_dss/postprocess/wMode1.mp4 --filePrefix f --fps ${FPS}
    
    # Make videos of second fluctuation mode 
    python src/utils/moviemaker.py ./exports/${2}_dss/postprocess/slices/ ./exports/${2}_dss/postprocess/uMode2.mp4 --filePrefix g --fps ${FPS}
    python src/utils/moviemaker.py ./exports/${2}_dss/postprocess/slices/ ./exports/${2}_dss/postprocess/vMode2.mp4 --filePrefix h --fps ${FPS}
    python src/utils/moviemaker.py ./exports/${2}_dss/postprocess/slices/ ./exports/${2}_dss/postprocess/wMode2.mp4 --filePrefix i --fps ${FPS}
elif [ "${1}" == "anims" ]; then
    NFILES=${4:-2700}
    FPS=${5:-30}

#    #rm ./exports/${2}/mp4s/slices/*.png
    python src/post/reconstructionAnimations_TMP.py ./procdata/$2 ./exports/$2 $3 $NFILES
    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/u${3}.mp4 --filePrefix u --fps ${FPS}
    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/v${3}.mp4 --filePrefix v --fps ${FPS}
    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/w${3}.mp4 --filePrefix w --fps ${FPS}

#    python src/post/modeInteraction.py ./exports/$2 --vmodes 1 --wmodes 1 --filePrefix a --nfiles $NFILES
#    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/v1w1.mp4 --filePrefix a --fps ${FPS}
#   
#    python src/post/modeInteraction.py ./exports/$2 2 2 b $NFILES
#    python src/post/modeInteraction.py ./exports/$2 --vmodes 2 --wmodes 2 --filePrefix b --nfiles $NFILES
#    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/v2w2.mp4 --filePrefix b --fps ${FPS}
#   
#    python src/post/modeInteraction.py ./exports/$2 3 3 c $NFILES
#    python src/post/modeInteraction.py ./exports/$2 --vmodes 3 --wmodes 3 --filePrefix c --nfiles $NFILES
#    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/v3w3.mp4 --filePrefix c --fps ${FPS}
#   
#    python src/post/modeInteraction.py ./exports/$2 --vmodes 1 2 --wmodes 1 2 --filePrefix d --nfiles $NFILES
#    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/v1t2w1t2.mp4 --filePrefix d --fps ${FPS}
#
#    modeArray=($(seq 1 1 100))
#    python src/post/modeInteraction.py ./exports/$2 --vmodes ${modeArray[@]} --wmodes ${modeArray[@]} --filePrefix e --nfiles $NFILES
#    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/v1t100w1t100.mp4 --filePrefix e --fps ${FPS}
#    
#    modeArray=($(seq 1 1 250))
#    python src/post/modeInteraction.py ./exports/$2 --vmodes ${modeArray[@]} --wmodes ${modeArray[@]} --filePrefix f --nfiles $NFILES
#    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/v1t250w1t250.mp4 --filePrefix f --fps ${FPS}
##elif [ "${1}" == "amm" ]; then
##    FPS=${4:-30}
##    
##    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/u${3}.mp4 --filePrefix u --fps ${FPS}
##    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/v${3}.mp4 --filePrefix v --fps ${FPS}
##    python src/utils/moviemaker.py ./exports/${2}/mp4s/slices/ ./exports/${2}/mp4s/w${3}.mp4 --filePrefix w --fps ${FPS}
fi

#### ================= ####
#### Timer Information ####
#### ================= ####
echo "" # extra whiteline
if (( $SECONDS > 3600 )); then
    let "hours=SECONDS/3600"
    let "minutes=(SECONDS%3600)/60"
    let "seconds=(SECONDS%3600)%60"
    echo "Decomposition completed in $hours hour(s), $minutes minute(s) and $seconds second(s)" 
elif (( $SECONDS > 60 )); then
    let "minutes=(SECONDS%3600)/60"
    let "seconds=(SECONDS%3600)%60"
    echo "Decomposition completed in $minutes minute(s) and $seconds second(s)"
else
    echo "Decomposition completed in $SECONDS seconds"
fi

