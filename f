#!/bin/bash
## Timer solution used in https://unix.stackexchange.com/questions/53841/how-to-use-a-timer-in-bash
SECONDS=0
## Hardcoded number of processes
NP=4

## Default
if [ "$1" == "" ]; then
 echo "filter rawdata files in a folder of /rawdata. Currently only accepts TCFS,     "
 echo "which are stored in folders with the prefix 'tau' and followed by the Retau    "
 echo "number associated to the TCF.                                                  "
 echo "   tcf - turbulent channel flow"
 echo "" 
 echo "syntax:                                                                        "
 echo "        f tcf {Retau}                                                          "
 echo ""
 echo "input:                                                                         "
 echo "        {Retau} - Friction velocity Reynolds number                            "
 #echo "                                                                        "
 exit
fi

## Filter TCF data
if [ $1 = "tcf" ]; then
   if [ "$2" == "" ]; then
      echo "missing Retau parameter"
      exit
   else
      #### =================== ####
      #### Prepare directories ####
      #### =================== ####
      echo "Preparing directories"
      rm -f log

      ## Remove all existing data within procdata and create a new folder
      if [ -d ./procdata/tau$2 ]; then
	 rm -r ./procdata/tau$2
      fi
      mkdir ./procdata/tau$2
      
      ## Remove all existing chunks if there are any
      if [ -n "$(ls ./rawdata/tau$2/ | grep dt)" ]; then
	 rm ./rawdata/tau$2/dt*
      fi

      ## Remove export folder if it exists: old data is not relevant anymore
      if [ -d ./exports/tau$2 ]; then
	 rm -r ./exports/tau$2
      fi

      ## Split all files into chunks via csplit
      echo "Splitting ./rawdata/tau$2/exPlane.dat into chunks"
      sleep 2s
      csplit -f ./rawdata/tau$2/dt -n 7 -z ./rawdata/tau$2/exPlane.dat /#/ '{*}'
      rm ./rawdata/tau$2/dt0000000 # this file just contains the header string

      echo "Cleaning files up"
      sleep 2s
   
      ## We append information from step.his to chunk files
      cleanfile(){
	 # $1 - chunk file filepath (file inclusive)
	 sed -i "s/^# t=//" $1
	 sed -i "s/ (y,z,u,v,w)//" $1
	 echo "cleaned $1" 
      }
      for i in $(ls ./rawdata/tau"$2"/ | grep dt); do
	 ((j=j%NP)); ((j++==0)) && wait
      	 cleanfile ./rawdata/tau$2/$i &
      done
      wait
      
      #### =========== ####
      #### Filter data ####
      #### =========== ####
      ## filter all rawdata files -> remove chunk files to conserve space in harddrive
      filter(){
	 python src/pre/filter_tcf.py $1 
         rm $1 
      }
      for i in $(ls ./rawdata/tau$2/ | grep dt); do
	 ((j=j%NP)); ((j++==0)) && wait
      	 filter ./rawdata/tau$2/$i &
      done
      wait
   fi
fi

#### ================= ####
#### Timer Information ####
#### ================= ####
echo "" # extra whiteline
if (( $SECONDS > 3600 )); then
    let "hours=SECONDS/3600"
    let "minutes=(SECONDS%3600)/60"
    let "seconds=(SECONDS%3600)%60"
    echo "Filtering completed in $hours hour(s), $minutes minute(s) and $seconds second(s)" 
elif (( $SECONDS > 60 )); then
    let "minutes=(SECONDS%3600)/60"
    let "seconds=(SECONDS%3600)%60"
    echo "Filtering completed in $minutes minute(s) and $seconds second(s)"
else
    echo "Filtering completed in $SECONDS seconds"
fi

