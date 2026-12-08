import sys, os, json, time
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
sys.path.insert(0,"models")
from h3vae2.minimax_h3_audio_vae import MiniMaxH3AudioVAE
SR=32000
tracks=json.load(open("data/musdb10/tracks.json"))
out="data/recon10"; os.makedirs(out,exist_ok=True)
vae=MiniMaxH3AudioVAE.from_pretrained("models/h3vae2"); m=vae.model
def ed(x):
    h=m.encoder(x)
    if getattr(m,"attn_proj",False): h=m.pre_block(h.transpose(1,2)).transpose(1,2)
    return m.decode(m.mean_proj(h))
def si_sdr(ref,est):
    ref=ref-ref.mean(); est=est-est.mean(); a=np.dot(est,ref)/(np.dot(ref,ref)+1e-12); e=est-a*ref
    return 10*np.log10((np.dot(ref,ref)+1e-12)/(np.dot(e,e)+1e-12))
def lsd(ref,est,n=512):
    S=np.abs(np.fft.rfft(ref,n))**2+1e-12; E=np.abs(np.fft.rfft(est,n))**2+1e-12
    return float(np.mean(np.sqrt((10*np.log10(S/E))**2)))
rows=[]
for trk in tracks:
    p=f"data/musdb10/{trk}/mixture.wav"
    a,sr=sf.read(p,always_2d=True); st=int(0.2*len(a)); seg=a[st:st+10*sr]
    ref=np.stack([resample_poly(seg[:,c],320,441) for c in range(2)],axis=1).astype(np.float32)
    t0=time.time(); recs=[]
    with torch.no_grad():
        for c in range(2):
            recs.append(ed(torch.from_numpy(ref[:,c][None,None,:])).numpy()[0,0])
    n=min(len(ref),len(recs[0])); rec=np.stack([recs[0][:n],recs[1][:n]],axis=1); r=ref[:n]
    d=os.path.join(out,trk.replace("/","_")); os.makedirs(d,exist_ok=True)
    sf.write(os.path.join(d,"ref.wav"),r,SR); sf.write(os.path.join(d,"rec.wav"),rec,SR)
    rows.append({"track":trk,"si_sdr":round(float(np.mean([si_sdr(r[:,c],rec[:,c]) for c in range(2)])),2),
                 "lsd":round(float(np.mean([lsd(r[:,c],rec[:,c]) for c in range(2)])),2),
                 "secs":round(time.time()-t0,1)})
    print("done",trk,rows[-1],flush=True)
json.dump(rows,open(os.path.join(out,"recon_metrics.json"),"w"),ensure_ascii=False,indent=1)
print("ALL DONE")
