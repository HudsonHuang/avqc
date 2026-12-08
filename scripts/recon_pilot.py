import sys, os, json, time
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
sys.path.insert(0,"models")
from h3vae2.minimax_h3_audio_vae import MiniMaxH3AudioVAE

SR=32000
vae=MiniMaxH3AudioVAE.from_pretrained("models/h3vae2")
m=vae.model
def encode_decode(x):
    # x: (1,1,T) float32
    h=m.encoder(x)
    if getattr(m,"attn_proj",False):
        h=m.pre_block(h.transpose(1,2)).transpose(1,2)
    z=m.mean_proj(h)
    y=m.decode(z)
    return y
def si_sdr(ref, est):
    ref=ref-ref.mean(); est=est-est.mean()
    a=np.dot(est,ref)/(np.dot(ref,ref)+1e-12)
    e=est-a*ref
    return 10*np.log10((np.dot(ref,ref)+1e-12)/(np.dot(e,e)+1e-12))
def lsd(ref, est, n=512):
    S=np.abs(np.fft.rfft(ref,n))**2+1e-12; E=np.abs(np.fft.rfft(est,n))**2+1e-12
    return float(np.mean(np.sqrt((10*np.log10(S/E))**2)))

trk=json.load(open("data/musdb10/tracks.json"))[0]
p=f"data/musdb10/{trk}/mixture.wav"
audio,sr=sf.read(p, always_2d=True)
start=int(0.2*len(audio)); seg=audio[start:start+10*sr]
for c in range(seg.shape[1]):
    seg[:,c]=seg[:,c]
res=np.stack([resample_poly(seg[:,c],320,441) for c in range(2)],axis=1).astype(np.float32)
print("seg",res.shape,"sr",SR)
t0=time.time()
outs=[]
with torch.no_grad():
    for c in range(2):
        x=torch.from_numpy(res[:,c][None,None,:])
        y=encode_decode(x).numpy()[0,0]
        outs.append(y)
print("vae time %.1fs for 10s stereo"%(time.time()-t0))
n=min(len(res),len(outs[0]))
rec=np.stack([outs[0][:n],outs[1][:n]],axis=1)
ref=res[:n]
print("SI-SDR L %.2f dB, R %.2f dB"%(si_sdr(ref[:,0],rec[:,0]),si_sdr(ref[:,1],rec[:,1])))
print("LSD L %.2f dB, R %.2f dB"%(lsd(ref[:,0],rec[:,0]),lsd(ref[:,1],rec[:,1])))
os.makedirs("data/recon_pilot",exist_ok=True)
sf.write("data/recon_pilot/ref.wav",ref,SR)
sf.write("data/recon_pilot/rec.wav",rec,SR)
print("saved")
