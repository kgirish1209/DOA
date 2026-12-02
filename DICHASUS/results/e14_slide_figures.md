# E14 slide figures (numbers quoted on the slides)

DAS vs Capon (M=8, 10 dB, N=200, true -5/5): DAS peaks [-0.1 27.8], Capon peaks [-4.85  4.95]
MUSIC vs ML (M=4, 10 dB, N=200, true -20/20): MUSIC [-19.75  20.  ], ML [-19.75  20.  ]
MUSIC vs Min-Norm (M=8, N=50, sources 0/3 deg, 200 trials): 30 dB {'MUSIC': 100.0, 'Min-Norm': 100.0}; 10 dB {'MUSIC': 7.0, 'Min-Norm': 57.0}
Root-MUSIC (M=8, 10 dB, N=200, true -20/15): estimates [-19.88  14.95], |z| of selected [0.993 0.992]
Resolution vs SNR (M=8, N=100, 0/8 deg, 150 trials), percent resolved:
SNR   -10    -5     0     5    10    15    20
Conventional     0     0     0     0     0     0     0
Capon            0     0     2    87   100   100   100
LP               5    14    35    48    67    81    87
ML              63   100   100   100   100   100   100
MUSIC            4    51    99   100   100   100   100
Root-MUSIC      28    99   100   100   100   100   100
Min-Norm        16    84   100   100   100   100   100
Real data: median eigenvalues dB [  0.   -7.8 -12.9 -18.2 -24.1 -28.7 -34.1 -40.4]; orthogonality true 0.235 random 0.980
Real data medians M=8: Root-MUSIC 1.96, Conventional 1.97, ML 1.97, MUSIC 1.99, Capon 2.77, Min-Norm 3.19, LP 21.68
