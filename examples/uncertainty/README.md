# Uncertainty examples

| Script | Data | Notes |
|---|---|---|
| `quickstart_synthetic.py` | none (generated) | **Start here.** About three minutes on two cores: lode modelling and geometry uncertainty on two synthetic lodes. |
| `syn_lode_geometry.py` | none (generated) | SYN-LODE validation: a continuous lode drilled by 90 holes. |
| `thalanga_geometry.py`, `thalanga_slope.py` | Thalanga VHMS deposit, Queensland | Validation on real drilling. Needs the 2 m composites of the Thalanga geometry study. |

```
python quickstart_synthetic.py
```

## Thalanga data

No Thalanga data is stored in this repository. Download GSQ dataset **DS100103**, *NEQ Deposit Atlas – Thalanga*
(Geological Survey of Queensland Open Data Portal, https://www.data.qld.gov.au/dataset/ds100103, Creative Commons
Attribution 4.0), resource *Thalanga 3D Model Source Data*, and build the composites with the public study code at
https://github.com/Ndonde79/thalanga-geometry (v1.1.0). Then:

```
python thalanga_geometry.py <composites.csv>
python thalanga_slope.py <composites.csv>
```

Source of the data: Geological Survey of Queensland, licensed under CC BY 4.0.
