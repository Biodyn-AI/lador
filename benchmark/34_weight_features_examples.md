# Weight-based biological features — from-scratch bilinear scGPT (val corr 0.726)

Features are eigenvectors of the bilinear interaction Q_u (WEIGHTS ONLY). Each is interpreted by its top-5%-activating cells (SAE-atlas style). p = fraction of 200 random directions that match or beat the feature.


## Layer 1 — 28/48 weight-features beat the random null

- **immune (purity 0.62, p=0.000)** — top genes: ARF1, SH3BGRL, DAZAP2, SLTM, PNISR, CLTA, CHP1, CSDE1, MAP1LC3B, HNRNPK
- **lung (purity 0.65, p=0.000)** — top genes: MBNL1, RPL27, RPL35, RAP1B, RPS29, RPSA, CALM1, RPL23A, HLA-DRB1, RPS3
- **kidney (purity 0.61, p=0.000) / kidney epithelial cell (purity 0.59, p=0.000)** — top genes: MBNL1, TPT1, NEAT1, FTH1, CELF2, EEF1A1, PTPRC, VIM, SYNE2, RPS13
- **immune (purity 0.73, p=0.000)** — top genes: TOMM7, RPS10, RPS24, COX7C, DDX5, RPS25, SSH2, EEF1B2, RPL22, RPL10P9
- **kidney (purity 0.61, p=0.005) / kidney epithelial cell (purity 0.59, p=0.000)** — top genes: OAZ1, TPT1, B2M, RPL21, FTH1, RPL36AL, EEF1A1, RPLP1, PABPC1, HNRNPU

## Layer 2 — 7/48 weight-features beat the random null

- **immune (purity 0.70, p=0.010)** — top genes: UBB, YBX1, COX7C, CAPZB, DDX5, SUMO2, UBL5, MT-ATP8, UQCRB, YWHAB
- **lung (purity 0.69, p=0.010) / macrophage (purity 0.54, p=0.025)** — top genes: TOMM7, ATP5MC2, CSDE1, YWHAZ, CCNI, OST4, PRRC2C, UQCRB, SRRM2, COX5B
- **Regulation Of DNA-templated Transcription (GO:0006355) (−log10p 6.8, p=0.030)** — top genes: JMJD1C, ARIH1, ADK, GNAQ, ZFAND3, KDM2A, STAT3, RPS6KA3, ELMO1, MBNL1
- **Positive Regulation Of DNA-templated Transcription (GO:0045893) (−log10p 6.2, p=0.035)** — top genes: HNRNPC, HNRNPA2B1, PNRC1, UBE2D3, RHOA, N4BP2L2, NFE2L2, RBM39, CAST, PHF20
- **Positive Regulation Of DNA-templated Transcription (GO:0045893) (−log10p 6.2, p=0.035)** — top genes: S100A6, SRGN, RPL23, NEAT1, TCF12, S100A10, MED13L, VIM, FKBP5, PICALM

## Layer 3 — 6/48 weight-features beat the random null

- **Lysosome (−log10p 9.3, p=0.010)** — top genes: S100A11, CTSB, GPX1, CTSS, TYROBP, ATP5F1E, CTSD, OAZ1, PSAP, SH3BGRL3
- **Lysosome (−log10p 9.3, p=0.010)** — top genes: RPS24, S100A11, RPS9, ATP5F1E, GPX1, RPL37A, CTSS, NPC2, CTSB, S100A6
- **kidney epithelial cell (purity 0.39, p=0.025) / Lysosome (−log10p 9.3, p=0.010)** — top genes: MALAT1, FTH1, RPL37A, S100A11, RPS24, PSAP, CTSB, CD63, CSTB, ATP5F1E
- **Lysosome (−log10p 9.3, p=0.010)** — top genes: S100A11, RPS24, ATP5F1E, OAZ1, AKAP13, CTSS, RPS9, TYROBP, GPX1, SIK3
- **Lysosome (−log10p 9.3, p=0.010)** — top genes: S100A11, CSTB, NPC2, CTSB, GPX1, CTSD, MT-ND4L, MGST3, SH3BGRL3, PSAP