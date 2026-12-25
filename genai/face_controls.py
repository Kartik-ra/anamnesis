# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""LivePortrait expression controls (the key-point directions used by its public expression editors)."""
import numpy as np
def delta(open=0,woo=0,smile=0,blink=0,brow=0,px=0,py=0):
    e=np.zeros((21,3),np.float32)
    e[19,1]+=open*.001; e[19,2]+=open*.0001; e[17,1]-=open*.0001
    e[14,1]+=woo*.001; e[3,1]+=woo*.001; e[7,1]+=woo*.001; e[17,2]-=woo*.001
    e[20,1]-=smile*.01; e[14,1]-=smile*.02; e[17,1]+=smile*.0065; e[17,2]+=smile*.003; e[13,1]-=smile*.00275; e[16,1]-=smile*.00275; e[3,1]-=smile*.0035; e[7,1]-=smile*.0035
    e[11,1]+=blink*.001; e[13,1]-=blink*.0003; e[15,1]+=blink*.001; e[16,1]-=blink*.0003
    if brow>0: e[1,1]+=brow*.001; e[2,1]-=brow*.001
    else: e[1,0]+=brow*.001; e[2,0]-=brow*.001; e[1,1]+=brow*.0003; e[2,1]-=brow*.0003
    if px>0: e[11,0]+=px*.0007; e[15,0]+=px*.001
    else: e[11,0]+=px*.001; e[15,0]+=px*.0007
    e[11,1]-=py*.001; e[15,1]-=py*.001
    return e.reshape(63)
