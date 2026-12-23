from pathlib import Path
import draw_state_consistent_figures_20261024 as F
import draw_research_freeze_20261024 as H
import pandas as pd

def main():
    F.setup();d=F.load();classes=F.marker_classes(d)
    out=F.ROOT/'outputs/Local_state_geometry_v31_20261024'
    for p in ['panels','_build','data','evidence']:(out/p).mkdir(exist_ok=True)
    frames=[]
    for rid,identity in F.CASES:
        frames.append(pd.read_csv(out/f'{rid}_{identity}/REWIRED_EDGES.csv'))
    d['edges']=pd.concat(frames,ignore_index=True)
    # New hypothesis is still unaccepted. This internal render is not a
    # delivered final figure or an overwrite of any previous research release.
    F.OUT=out;H.OUT=out;F.G.OUT=out
    F.figure1(d,classes)

if __name__=='__main__':main()
