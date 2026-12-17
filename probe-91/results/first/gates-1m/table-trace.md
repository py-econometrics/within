## difficult:1000000/default, threads 1: checksum same
- design: ins 15.9M → 15.9M (1.000×); wall 0.00125 [0.00114–0.00168] → 0.0012 [0.00119–0.00145] s 0.960×, within spread; peak 838kB → 838kB (1.000×)
- setup: ins 190M → 198M (1.046×); wall 0.00908 [0.00869–0.00954] → 0.00954 [0.00924–0.00988] s 1.051×, within spread; peak 3.59MB → 3.59MB (1.000×)
- solve: ins 2.14G → 2.12G (0.989×); wall 0.1093 [0.104–0.1155] → 0.1084 [0.1035–0.1108] s 0.992×, within spread; peak 35.9MB → 35.9MB (1.000×)
- total: ins 2.35G → 2.34G (0.994×); wall 0.1198 [0.1139–0.1267] → 0.1192 [0.114–0.1221] s 0.995×, within spread; peak 35.9MB → 35.9MB (1.000×)

## difficult:1000000/default, threads 4: checksum same
- design: ins 23.2M → 24.1M (1.037×); wall 0.0012 [0.00116–0.00126] → 0.00125 [0.00116–0.00136] s 1.042×, within spread; peak 838kB → 838kB (1.000×)
- setup: ins 189M → 197M (1.046×); wall 0.00287 [0.00277–0.00287] → 0.00316 [0.0031–0.00322] s 1.101×, slower beyond spread; peak 3.59MB → 3.59MB (1.000×)
- solve: ins 2.19G → 2.17G (0.991×); wall 0.04678 [0.04482–0.04731] → 0.04594 [0.04542–0.04806] s 0.982×, within spread; peak 36MB → 36MB (0.999×)
- total: ins 2.4G → 2.39G (0.996×); wall 0.05085 [0.04875–0.05144] → 0.05038 [0.04971–0.05247] s 0.991×, within spread; peak 36MB → 36MB (0.999×)

## difficult:1000000/schwarz, threads 1: checksum same
- design: ins 16.5M → 16.5M (0.999×); wall 0.00141 [0.00121–0.00143] → 0.0013 [0.00115–0.00149] s 0.922×, within spread; peak 838kB → 838kB (1.000×)
- setup: ins 935M → 926M (0.990×); wall 0.05046 [0.04842–0.0518] → 0.05017 [0.0475–0.05184] s 0.994×, within spread; peak 28.7MB → 28.7MB (1.000×)
- solve: ins 903M → 902M (0.999×); wall 0.04341 [0.04173–0.04541] → 0.04401 [0.04162–0.04457] s 1.014×, within spread; peak 25.6MB → 25.6MB (1.000×)
- total: ins 1.86G → 1.84G (0.994×); wall 0.09567 [0.09143–0.09864] → 0.09553 [0.09027–0.0979] s 0.999×, within spread; peak 28.7MB → 28.7MB (1.000×)

## difficult:1000000/schwarz, threads 4: checksum same
- design: ins 23.5M → 23.5M (1.003×); wall 0.00128 [0.00117–0.00131] → 0.00127 [0.0012–0.0014] s 0.992×, within spread; peak 838kB → 838kB (1.000×)
- setup: ins 948M → 936M (0.987×); wall 0.02429 [0.02373–0.02488] → 0.02433 [0.02308–0.02496] s 1.002×, within spread; peak 28.8MB → 28.8MB (1.000×)
- solve: ins 926M → 926M (1.000×); wall 0.01692 [0.01621–0.01696] → 0.01683 [0.01624–0.01904] s 0.995×, within spread; peak 25.6MB → 25.6MB (1.000×)
- total: ins 1.9G → 1.89G (0.994×); wall 0.04218 [0.04124–0.04312] → 0.04256 [0.04066–0.04509] s 1.009×, within spread; peak 28.8MB → 28.8MB (1.000×)

## random:1000000/default, threads 4: checksum same
- design: ins 23.8M → 23.8M (0.998×); wall 0.00136 [0.00115–0.00146] → 0.00128 [0.00121–0.0013] s 0.941×, within spread; peak 838kB → 838kB (1.000×)
- setup: ins 189M → 198M (1.046×); wall 0.00305 [0.00299–0.00332] → 0.00333 [0.00329–0.0034] s 1.092×, within spread; peak 3.59MB → 3.59MB (1.000×)
- solve: ins 681M → 680M (0.998×); wall 0.01341 [0.01283–0.01358] → 0.01313 [0.01287–0.01366] s 0.979×, within spread; peak 25.6MB → 25.6MB (1.000×)
- total: ins 894M → 901M (1.008×); wall 0.01784 [0.0172–0.01803] → 0.01767 [0.01742–0.01834] s 0.990×, within spread; peak 25.6MB → 25.6MB (1.000×)

## slopes:1000000/default, threads 4: checksum same
- design: ins 31.2M → 31.6M (1.011×); wall 0.0018 [0.00172–0.0019] → 0.00183 [0.00177–0.00191] s 1.017×, within spread; peak 838kB → 838kB (1.000×)
- setup: ins 855M → 864M (1.011×); wall 0.01326 [0.01315–0.01397] → 0.014 [0.01289–0.01436] s 1.056×, within spread; peak 16.1MB → 16.1MB (1.000×)
- solve: ins 1.2G → 1.2G (1.000×); wall 0.02085 [0.02003–0.02179] → 0.02048 [0.01981–0.02645] s 0.982×, within spread; peak 27.2MB → 27.2MB (1.000×)
- total: ins 2.09G → 2.1G (1.005×); wall 0.03576 [0.03506–0.03765] → 0.03636 [0.03447–0.04265] s 1.017×, within spread; peak 27.2MB → 27.2MB (1.000×)

