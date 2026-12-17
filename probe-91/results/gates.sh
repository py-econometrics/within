#!/bin/sh
# Prototype for inflight#91: the gates campaign, small scale five rounds, large three.
cd /Users/kristof/Projects/proto-91/results
python3 gates.py gates-1m 5 difficult:1000000,1,default difficult:1000000,4,default difficult:1000000,1,schwarz difficult:1000000,4,schwarz random:1000000,4,default slopes:1000000,4,default
python3 gates.py gates-10m 3 difficult:10000000,1,default difficult:10000000,4,default difficult:10000000,1,schwarz difficult:10000000,4,schwarz random:10000000,4,default
