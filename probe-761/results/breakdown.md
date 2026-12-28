`breakdown <rows> <columns> <tol> <preconditioner>`, one-shot calls. *summed*: every scope of a name added up; *busy*: the time at least one of them ran; *self*: a scope less its children (negative where children ran at once).

## 1000000 1 1e-9 default, 1 thread(s)

```
wall 0.1820 | fields: total 0.1820 setup 0.0764 solve(max) 0.0971
name           summed     busy
arrange        0.0000   0.0000
assemble       0.0167   0.0167
design         0.0026   0.0026
diagonal       0.0000   0.0000
domain         0.0050   0.0050
escalation     0.0520   0.0520
fit            0.0084   0.0085
form           0.0280   0.0280
lsmr           0.0971   0.0971
reduce         0.0168   0.0168
rhs            0.0024   0.0024
schwarz        0.0515   0.0515
setup          0.0219   0.0220
solve          0.1601   0.1601
within         0.1820   0.1820
    incl     self     n  path
  0.1820   0.0000     1  within
  0.0219   0.0193     1  within/setup
  0.0026   0.0026     1  within/setup/design
  0.0000   0.0000     1  within/setup/diagonal
  0.1601   0.0000     1  within/solve
  0.0520   0.0005     1  within/solve/escalation
  0.0515   0.0017     1  within/solve/escalation/schwarz
  0.0050   0.0050     3  within/solve/escalation/schwarz/domain
  0.0280   0.0280     2  within/solve/escalation/schwarz/form
  0.0168   0.0001     3  within/solve/escalation/schwarz/reduce
  0.0000   0.0000     3  within/solve/escalation/schwarz/reduce/arrange
  0.0167   0.0167     3  within/solve/escalation/schwarz/reduce/assemble
  0.0084   0.0084     2  within/solve/fit
  0.0971   0.0971     2  within/solve/lsmr
  0.0024   0.0024     2  within/solve/rhs
```

## 1000000 1 1e-9 default, 4 thread(s)

```
wall 0.7820 | fields: total 0.7820 setup 0.0738 solve(max) 0.7001
name           summed     busy
arrange        0.0000   0.0000
assemble       0.0192   0.0161
design         0.0021   0.0021
diagonal       0.0000   0.0000
domain         0.0070   0.0070
escalation     0.0493   0.0493
fit            0.0080   0.0081
form           0.0314   0.0314
lsmr           0.7001   0.7001
reduce         0.0193   0.0161
rhs            0.0054   0.0054
schwarz        0.0491   0.0491
setup          0.0191   0.0192
solve          0.7629   0.7629
within         0.7820   0.7820
    incl     self     n  path
  0.7820   0.0000     1  within
  0.0191   0.0170     1  within/setup
  0.0021   0.0021     1  within/setup/design
  0.0000   0.0000     1  within/setup/diagonal
  0.7629   0.0001     1  within/solve
  0.0493   0.0002     1  within/solve/escalation
  0.0491  -0.0087     1  within/solve/escalation/schwarz
  0.0070   0.0070     3  within/solve/escalation/schwarz/domain
  0.0314   0.0314     2  within/solve/escalation/schwarz/form
  0.0193   0.0001     3  within/solve/escalation/schwarz/reduce
  0.0000   0.0000     3  within/solve/escalation/schwarz/reduce/arrange
  0.0192   0.0192     3  within/solve/escalation/schwarz/reduce/assemble
  0.0080   0.0080     2  within/solve/fit
  0.7001   0.7001     2  within/solve/lsmr
  0.0054   0.0054     2  within/solve/rhs
```

## 1000000 12 1e-9 default, 1 thread(s)

```
wall 1.1750 | fields: total 1.1750 setup 0.1314 solve(max) 0.5561
name           summed     busy
arrange        0.0000   0.0000
assemble       0.0158   0.0158
block          0.5841   0.5841
column         0.4559   0.4560
design         0.0609   0.0609
diagonal       0.0000   0.0000
domain         0.0049   0.0049
escalation     0.0522   0.0522
fit            0.0693   0.0693
form           0.0296   0.0296
lsmr           0.9337   0.9337
reduce         0.0158   0.0158
rhs            0.0368   0.0369
schwarz        0.0520   0.0520
setup          0.0792   0.0792
solve          1.0958   1.0958
within         1.1750   1.1750
    incl     self     n  path
  1.1750   0.0000     1  within
  0.0792   0.0182     1  within/setup
  0.0609   0.0609     1  within/setup/design
  0.0000   0.0000     1  within/setup/diagonal
  1.0958   0.0036     1  within/solve
  0.5841   0.0000     1  within/solve/block
  0.0693   0.0693     1  within/solve/block/fit
  0.5148   0.5148     1  within/solve/block/lsmr
  0.0000   0.0000     1  within/solve/block/rhs
  0.4559   0.0003    12  within/solve/column
  0.0000   0.0000    12  within/solve/column/fit
  0.4189   0.4189    12  within/solve/column/lsmr
  0.0368   0.0368    12  within/solve/column/rhs
  0.0522   0.0002     1  within/solve/escalation
  0.0520   0.0017     1  within/solve/escalation/schwarz
  0.0049   0.0049     3  within/solve/escalation/schwarz/domain
  0.0296   0.0296     2  within/solve/escalation/schwarz/form
  0.0158   0.0000     3  within/solve/escalation/schwarz/reduce
  0.0000   0.0000     3  within/solve/escalation/schwarz/reduce/arrange
  0.0158   0.0158     3  within/solve/escalation/schwarz/reduce/assemble
```

## 1000000 12 1e-9 default, 4 thread(s)

```
wall 0.7033 | fields: total 0.7033 setup 0.0509 solve(max) 0.5263
name           summed     busy
arrange        0.0000   0.0000
assemble       0.0114   0.0090
block          0.4119   0.4120
column         0.7325   0.2364
design         0.0018   0.0018
diagonal       0.0000   0.0000
domain         0.0096   0.0096
escalation     0.0412   0.0412
fit            0.0299   0.0300
form           0.0302   0.0302
lsmr           1.0747   0.6146
reduce         0.0115   0.0091
rhs            0.0395   0.0320
schwarz        0.0410   0.0410
setup          0.0096   0.0096
solve          0.6936   0.6936
within         0.7033   0.7033
    incl     self     n  path
  0.7033   0.0000     1  within
  0.0096   0.0078     1  within/setup
  0.0018   0.0018     1  within/setup/design
  0.0000   0.0000     1  within/setup/diagonal
  0.6936  -0.4920     1  within/solve
  0.4119   0.0000     1  within/solve/block
  0.0299   0.0299     1  within/solve/block/fit
  0.3819   0.3819     1  within/solve/block/lsmr
  0.0000   0.0000     1  within/solve/block/rhs
  0.7325   0.0002    12  within/solve/column
  0.0000   0.0000    12  within/solve/column/fit
  0.6927   0.6927    12  within/solve/column/lsmr
  0.0395   0.0395    12  within/solve/column/rhs
  0.0412   0.0003     1  within/solve/escalation
  0.0410  -0.0104     1  within/solve/escalation/schwarz
  0.0096   0.0096     3  within/solve/escalation/schwarz/domain
  0.0302   0.0302     2  within/solve/escalation/schwarz/form
  0.0115   0.0001     3  within/solve/escalation/schwarz/reduce
  0.0000   0.0000     3  within/solve/escalation/schwarz/reduce/arrange
  0.0114   0.0114     3  within/solve/escalation/schwarz/reduce/assemble
```

## 10000000 8 1e-6 schwarz, 1 thread(s)

```
wall 4.3586 | fields: total 4.3586 setup 0.7236 solve(max) 2.9492
name           summed     busy
arrange        0.0000   0.0000
assemble       0.1382   0.1382
block          3.6123   3.6123
design         0.0418   0.0418
domain         0.0473   0.0473
fit            0.4611   0.4611
form           0.3302   0.3302
lsmr           2.9491   2.9492
reduce         0.1395   0.1395
rhs            0.2020   0.2020
schwarz        0.5306   0.5306
setup          0.7236   0.7236
solve          3.6350   3.6350
within         4.3586   4.3586
    incl     self     n  path
  4.3586   0.0000     1  within
  0.7236   0.1512     1  within/setup
  0.0418   0.0418     1  within/setup/design
  0.5306   0.0135     1  within/setup/schwarz
  0.0473   0.0473     3  within/setup/schwarz/domain
  0.3302   0.3302     2  within/setup/schwarz/form
  0.1395   0.0013     3  within/setup/schwarz/reduce
  0.0000   0.0000     3  within/setup/schwarz/reduce/arrange
  0.1382   0.1382     3  within/setup/schwarz/reduce/assemble
  3.6350   0.0227     1  within/solve
  3.6123   0.0000     1  within/solve/block
  0.4611   0.4611     1  within/solve/block/fit
  2.9491   2.9491     1  within/solve/block/lsmr
  0.2020   0.2020     1  within/solve/block/rhs
```

## 10000000 8 1e-6 schwarz, 4 thread(s)

```
wall 2.8729 | fields: total 2.8729 setup 0.3831 solve(max) 2.1804
name           summed     busy
arrange        0.0000   0.0000
assemble       0.1105   0.0958
block          2.4721   2.4721
design         0.0146   0.0146
domain         0.0679   0.0679
fit            0.1994   0.1994
form           0.2104   0.2104
lsmr           2.1804   2.1804
reduce         0.1112   0.0959
rhs            0.0923   0.0923
schwarz        0.3186   0.3186
setup          0.3831   0.3831
solve          2.4898   2.4898
within         2.8729   2.8729
    incl     self     n  path
  2.8729   0.0000     1  within
  0.3831   0.0499     1  within/setup
  0.0146   0.0146     1  within/setup/design
  0.3186  -0.0710     1  within/setup/schwarz
  0.0679   0.0679     3  within/setup/schwarz/domain
  0.2104   0.2104     2  within/setup/schwarz/form
  0.1112   0.0008     3  within/setup/schwarz/reduce
  0.0000   0.0000     3  within/setup/schwarz/reduce/arrange
  0.1105   0.1105     3  within/setup/schwarz/reduce/assemble
  2.4898   0.0176     1  within/solve
  2.4721   0.0000     1  within/solve/block
  0.1994   0.1994     1  within/solve/block/fit
  2.1804   2.1804     1  within/solve/block/lsmr
  0.0923   0.0923     1  within/solve/block/rhs
```
