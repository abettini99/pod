#!/bin/bash

if [ "$1" == "" ]; then
   echo "check (c) nekRS (n) using files found in ./nekdata, ./exports for     "
   echo "debugging purposes.                                                   "
   echo "   t  - temporal amplitude of {mode#} at time {t}                     "
   echo "   s  - spatial value of {mode#} at point({y}{z})                     "
   echo "   v  - total modal value of {#modes} at time {t} and point ({y}{z})  "
   echo "        using nekRS prototypical class made in Python                 "
   echo "   ip - interpolated  (i) inflow profiles (p) as a function of time,  "
   echo "        returning profile right after evaluation in BC user function  "
   echo "   rp - reconstructed (r) inflow profiles (p) as a function of time,  "
   echo "        returning profile as evaluated during statistics calculation  "
   echo ""
   echo "syntax: pn t  {casefolder} {mode#}  {t}                               "
   echo "        pn s  {casefolder} {mode#}      {y} {z}                       "
   echo "        pn v  {casefolder} {#modes} {t} {y} {z}                       "
   echo "        pn ip {casefolder}                                            "
   echo "        pn rp                                                         "
   exit
fi

if [ $1 = "t" ]; then 
   python src/nekcheck/mode_temporal.py u ./exports/$2 $3 $4
   python src/nekcheck/mode_temporal.py v ./exports/$2 $3 $4
   python src/nekcheck/mode_temporal.py w ./exports/$2 $3 $4
   #python src/nekcheck/mode_temporal.py p ./exports/$2 $3 $4
elif [ $1 = "s" ]; then
   python src/nekcheck/mode_spatial.py u ./exports/$2 $3 $4 $5
   python src/nekcheck/mode_spatial.py v ./exports/$2 $3 $4 $5
   python src/nekcheck/mode_spatial.py w ./exports/$2 $3 $4 $5
   #python src/nekcheck/mode_spatial.py p ./exports/$2 $3 $4 $5
elif [ $1 = "v" ]; then 
   python src/nekcheck/mode_value.py u ./exports/$2 $3 $4 $5 $6
   python src/nekcheck/mode_value.py v ./exports/$2 $3 $4 $5 $6
   python src/nekcheck/mode_value.py w ./exports/$2 $3 $4 $5 $6
   #python src/nekcheck/mode_value.py p ./exports/$2 $3 $4 $5 $6
elif [ "$1" == "ip" ]; then 
   python src/nekcheck/profile_interpolated.py ./exports/$2
elif [ "$1" == "rp" ]; then # TODO
   python src/nekcheck/profile_reconstructed.py
fi
