import json, os, time
import numpy as np, soundfile as sf, torch
from stable_audio_tools.models.autoencoders import create_autoencoder_from_config
from safetensors.torch import load_file
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg=json.load(open(os.path.join(ROOT,"models/sao/model_config.json")))
pt=cfg["model"]["pretransform"]
ae=create_autoencoder_from_config({"model":pt["config"],"sample_rate":cfg["sample_rate"]})
sd=load_file(os.path.join(ROOT,"models/sao/model.safetensors"))
sub={k[len("pretransform.model."):]:v for k,v in sd.items() if k.startswith("pretransform.model.")}
ae.load_state_dict(sub, strict=True); ae.eval()
tracks=json.load(open(os.path.join(ROOT,"data/musdb10/tracks.json")))
out=os.path.join(ROOT,"data/recon_sao"); os.makedirs(out,exist_ok=True)
for trk in tracks:
    a,sr=sf.read(os.path.join(ROOT,"data/musdb10",trk,"mixture.wav"), always_2d=True)
    seg=a[10*sr:20*sr].T.astype(np.float32)  # second 10 s
    t0=time.time()
    with torch.no_grad():
        z=ae.encode(torch.from_numpy(seg)[None]); y=ae.decode(z)
    rec=y[0].numpy().T
    n=min(seg.shape[1], rec.shape[0])
    d=os.path.join(out,trk.replace("/","_")); os.makedirs(d,exist_ok=True)
    sf.write(os.path.join(d,"ref.wav"), seg[:, :n].T, sr)
    sf.write(os.path.join(d,"rec.wav"), rec[:n], sr)
    print("done",trk[:30],"%.1fs"%(time.time()-t0),flush=True)
print("ALL DONE")
